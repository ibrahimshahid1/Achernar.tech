"""Train COC segmentation on frozen human regions; optional explicit teacher ablation.

python -m ml.train.train_cloud_segmentation --output ml/checkpoints/coc/human-tiny
The untouched final test is never opened by this entry point.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from importlib.metadata import version
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from ml.coc import CLASS_NAMES, CONTRACT_VERSION
from ml.coc.data import HumanCloudDataset, TeacherCloudDataset, contamination_balanced_weights, inspect_human_dataset
from ml.coc.provenance import capture_sources
from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval.cloud_segmentation_metrics import CloudSegmentationMetrics
from ml.models.cloud_classifier import CloudSegmenter, variant_config
from ml.models.cloud_losses import masked_cross_entropy, masked_teacher_kl


def choose_device(requested):
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS unavailable")
    return requested


def evaluate(model, loader, device):
    metrics = CloudSegmentationMetrics()
    confident_contamination_to_sky = Counter()
    loss_sum, valid_count = 0.0, 0
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            image, target = batch["image"].to(device), batch["mask"].to(device)
            logits = model(image)
            count = int((target != 255).sum().item())
            loss_sum += float(masked_cross_entropy(logits, target).item()) * count
            valid_count += count
            prediction = logits.argmax(1)
            confidently_wrong = ((target == 2) & (prediction == 0)
                                  & (logits.softmax(1).amax(1) >= 0.8))
            for episode, pixels in zip(batch["split_group"], confidently_wrong.sum((1, 2)).tolist(), strict=True):
                confident_contamination_to_sky[episode] += pixels
            metrics.update(prediction.cpu().numpy(), target.cpu().numpy(),
                           split_groups=batch["split_group"], camera_eras=batch["camera_era"])
    result = metrics.compute()
    result["unweighted_partial_cross_entropy"] = loss_sum / valid_count if valid_count else None
    result["max_softmax_diagnostic_threshold"] = 0.8
    result["overall"]["confident_contamination_to_sky_pixels"] = confident_contamination_to_sky.total()
    for episode, summary in result["by_episode"].items():
        summary["confident_contamination_to_sky_pixels"] = confident_contamination_to_sky[episode]
    return result


def constant_baseline(loader, training_counts):
    """Train-majority reference at the same resized annotated pixels."""
    metrics = CloudSegmentationMetrics()
    label = int(np.argmax(training_counts))
    for batch in loader:
        target = batch["mask"].numpy()
        metrics.update(np.full_like(target, label), target,
                       split_groups=batch["split_group"], camera_eras=batch["camera_era"])
    return {"reference": "train_pixel_majority", "predicted_class": CLASS_NAMES[label], "metrics": metrics.compute()}


def checkpoint_write(path, value):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def teacher_accepted_counts(teacher, content, student_dtype, threshold):
    """Count the untempered teacher argmax among the same pixels used for KL."""
    reference = teacher.detach().to(dtype=student_dtype)
    confidence = reference.softmax(1).amax(1)
    selected = content & (confidence >= threshold)
    predicted = reference.argmax(1)
    return [(selected & (predicted == index)).sum().item() for index in range(len(CLASS_NAMES))]


def initialize_model(variant, *, pair_tiny_augmentation=False):
    """Match the CPU augmentation stream of a tiny trial at the same seed.

    D4 draws use the global CPU RNG. Wider layers otherwise consume extra
    draws at initialization. Preserve their own initialization but advance
    the training stream by the reference model's draws in paired experiments.
    """
    if not pair_tiny_augmentation or variant == "tiny":
        return CloudSegmenter(variant=variant)
    with torch.random.fork_rng(devices=[]):
        model = CloudSegmenter(variant=variant)
    CloudSegmenter(variant="tiny")
    return model


def train(config):
    output = Path(config["output"])
    # Prevent accidental mixing/overwriting of evidence from different runs.
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Use a fresh output directory; existing runs are immutable")
    learning_rate = config["learning_rate"]
    weight_decay = config.get("weight_decay", 1e-4)
    schedule = config.get("learning_rate_schedule", "fixed")
    if (config["epochs"] < 1 or config["batch_size"] < 1 or not math.isfinite(learning_rate)
            or learning_rate <= 0 or not math.isfinite(weight_decay) or weight_decay < 0
            or schedule not in {"fixed", "cosine"}):
        raise ValueError("Invalid optimizer configuration")
    seed = config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(True)
    device = choose_device(config["device"])
    identity = inspect_human_dataset(config["human_root"], verify_splits={"train", "validation"})
    reserved = None
    if config.get("reserve_calibration"):
        from ml.coc.calibration_split import calibration_split
        if config["teacher_root"]:
            raise ValueError("Calibration episodes require human-only training")
        reserved = calibration_split(config["human_root"])
    train_data = HumanCloudDataset(config["human_root"], "train", config["size"],
                                   augment=config["augment"], cache=config["cache"],
                                   training_ids=reserved["samples"]["fit"] if reserved else None)
    validation = HumanCloudDataset(config["human_root"], "validation", config["size"], cache=config["cache"])
    if not len(train_data) or not len(validation):
        raise ValueError("Nonempty train and validation partitions required")
    per_image_counts = train_data.pixel_counts_by_image()
    counts = per_image_counts.sum(axis=0)
    if np.any(counts == 0):
        raise ValueError("Each class needs human training support")
    # Inverse-square-root weights are train-only, normalized to mean 1.
    weights = 1 / np.sqrt(counts.astype(np.float64))
    weights /= weights.mean()
    sampling = config.get("human_sampling", "uniform")
    sampler, qualifying = None, []
    if sampling == "contamination-balanced":
        episodes = [row["split_group"] for row in train_data.records]
        sampling_weights, qualifying = contamination_balanced_weights(episodes, per_image_counts)
        sampler = WeightedRandomSampler(sampling_weights, num_samples=len(train_data), replacement=True,
                                        generator=torch.Generator().manual_seed(seed))
    elif sampling != "uniform":
        raise ValueError("Unknown human sampling mode")
    loader = DataLoader(train_data, batch_size=config["batch_size"], shuffle=sampler is None, sampler=sampler,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)
    val_loader = DataLoader(validation, batch_size=config["batch_size"], num_workers=0)
    teacher, teacher_loader = None, None
    pool_seed = config.get("teacher_pool_seed")
    expected_pool = config.get("teacher_expected_pool_sha256")
    if config["teacher_root"]:
        if config["teacher_weight"] <= 0:
            raise ValueError("Teacher ablation needs positive explicit teacher weight")
        pool_seed = seed if pool_seed is None else pool_seed
        teacher = TeacherCloudDataset(config["teacher_root"], config["human_root"], config["size"],
                                       config["teacher_limit"], pool_seed)
        if expected_pool is not None and teacher.identity["selected_ids_sha256"] != expected_pool:
            raise ValueError("Teacher pool digest does not match the frozen selection")
        teacher_loader = DataLoader(teacher, batch_size=config["batch_size"], shuffle=True,
                                    generator=torch.Generator().manual_seed(seed + 1), num_workers=0)
        write_json(output / "teacher_selected_ids.json", teacher.ids)
    elif config["teacher_weight"] != 0:
        raise ValueError("Teacher weight requires an explicit teacher root")
    elif pool_seed is not None or expected_pool is not None:
        raise ValueError("Teacher pool options require an explicit teacher root")
    model = initialize_model(config["variant"], pair_tiny_augmentation=config.get(
        "pair_tiny_augmentation", False)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    # An update uses the current rate. Advance once afterwards, including
    # after the short final batch. The budget ends at zero with no restart.
    total_updates = config["epochs"] * len(loader)
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_updates, eta_min=0.0)
                 if schedule == "cosine" else None)
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    baseline = constant_baseline(val_loader, counts)
    repo_root = Path(__file__).resolve().parents[2]
    source_files = [repo_root / path for path in ["ml/train/train_cloud_segmentation.py", "ml/coc/data.py",
        "ml/coc/__init__.py", "ml/coc/provenance.py", "ml/models/cloud_classifier.py", "ml/models/cloud_losses.py",
        "ml/eval/cloud_segmentation_metrics.py", "ml/data_pipeline/import_public_cloud.py",
        "ml/data_pipeline/public_common.py", "ml/data_pipeline/lenghu_bulk_dataset.py", "ml/requirements-coc.lock.txt"]]
    if reserved:
        source_files.append(repo_root / "ml/coc/calibration_split.py")
    run = {"contract_version": CONTRACT_VERSION, "task": "cloud_segmentation", "class_order": list(CLASS_NAMES),
           **({"calibration_split": reserved} if reserved else {}),
           "created_at": datetime.now(timezone.utc).isoformat(), "config": config, "device": device,
           "versions": {"python": os.sys.version.split()[0], "torch": str(torch.__version__),
                        "numpy": np.__version__, "pillow": version("pillow")},
           "architecture": variant_config(config["variant"]),
           "parameter_count": sum(p.numel() for p in model.parameters()), "dataset": identity,
           "training_images": len(train_data), "validation_images": len(validation), "training_pixel_counts": counts.tolist(),
           "class_weights": weights.tolist(), "teacher": (teacher.identity | {"pool_seed": pool_seed}) if teacher else None,
           "human_sampling": {"mode": sampling, "training_draws_per_epoch": len(train_data),
                              "contamination_bearing_episodes": qualifying},
           "optimizer": {"type": "AdamW", "learning_rate": learning_rate, "weight_decay": weight_decay,
                         "learning_rate_schedule": schedule, "schedule_unit": "optimizer_update",
                         "updates_per_epoch": len(loader), "total_updates": total_updates},
           "source_sha256": {str(p.relative_to(repo_root)): sha256_file(p) for p in source_files},
           "baseline": baseline, "selection": "minimum unweighted validation partial cross entropy",
           "runtime_eligible": False, "promotion_status": "research", "final_test_used": False,
           "limitations": ["Partial-region metrics; unannotated pixels ignored.",
                           "No calibrated cloud presence, transparency, rain or control authority.",
                           "Temporal episodes share source cameras; local R50 transfer unvalidated."]}
    write_json(output / "run.json", run)
    capture_sources(output, source_files, repo_root)
    best_loss, best_epoch, history = float("inf"), 0, []
    teacher_visits = []
    start = time.perf_counter()
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        update_rates = []
        human_loss, kd_loss, steps, teacher_pixels = 0.0, 0.0, 0, 0
        visited_ids, accepted_classes, human_visits = Counter(), Counter(), Counter()
        teacher_iterator = iter(teacher_loader) if teacher_loader is not None else None
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch["image"].to(device))
            loss_human = masked_cross_entropy(logits, batch["mask"].to(device), class_weights=class_weights)
            loss = loss_human
            if teacher_iterator is not None:
                try:
                    tb = next(teacher_iterator)
                except StopIteration:
                    teacher_iterator = iter(teacher_loader)
                    tb = next(teacher_iterator)
                teacher_logits = model(tb["image"].to(device))
                reference, content = tb["teacher_logits"].to(device), tb["content_mask"].to(device)
                loss_teacher, selected = masked_teacher_kl(teacher_logits, reference,
                    content, temperature=config["teacher_temperature"],
                    confidence_threshold=config["teacher_confidence"])
                accepted = teacher_accepted_counts(reference, content, teacher_logits.dtype, config["teacher_confidence"])
                if sum(accepted) != selected:
                    raise RuntimeError("Teacher class counts disagree with the distillation mask")
                accepted_classes.update(dict(zip(CLASS_NAMES, accepted, strict=True)))
                visited_ids.update(tb["sample_id"])
                loss = loss + config["teacher_weight"] * loss_teacher
                kd_loss += float(loss_teacher.detach().item())
                teacher_pixels += selected
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss; stop rather than saving invalid weights")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            update_rates.append(optimizer.param_groups[0]["lr"])
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            if sampler is not None:
                human_visits.update(batch["split_group"])
            human_loss += float(loss_human.detach().item())
            steps += 1
        report = evaluate(model, val_loader, device)
        record = {"epoch": epoch, "train_weighted_ce_batch_mean": human_loss / steps,
                  "learning_rate": update_rates[0], "learning_rates_by_update": update_rates,
                  "teacher_kl_batch_mean": kd_loss / steps if teacher is not None else None,
                  "teacher_selected_pixels": teacher_pixels, "validation": report,
                  "elapsed_seconds": time.perf_counter() - start}
        record["next_learning_rate"] = optimizer.param_groups[0]["lr"]
        if sampler is not None:
            record["human_training_visits_by_episode"] = dict(human_visits)
        if teacher is not None:
            record["teacher_selected_pixels_by_class"] = dict(accepted_classes)
            teacher_visits.append({"epoch": epoch, "visit_counts_by_id": dict(visited_ids),
                                   "accepted_pixels_by_class": dict(accepted_classes)})
            write_json(output / "teacher_visits.json", teacher_visits)
        history.append(record)
        state = {"contract_version": CONTRACT_VERSION, "variant": config["variant"], "size": config["size"],
                 "class_order": list(CLASS_NAMES), "epoch": epoch, "state_dict": model.cpu().state_dict(),
                 "run_sha256": sha256_file(output / "run.json")}
        checkpoint_write(output / "last.pt", state)
        model.to(device)
        score = report["unweighted_partial_cross_entropy"]
        if score is not None and score < best_loss:
            best_loss, best_epoch = score, epoch
            checkpoint_write(output / "best.pt", state)
        write_json(output / "history.json", history)
        print(json.dumps({"epoch": epoch, "train_ce": record["train_weighted_ce_batch_mean"],
                          "validation_ce": score, "elapsed_seconds": round(record["elapsed_seconds"], 1)}), flush=True)
    best = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(best["state_dict"])
    model.to(device)
    quality = {"contract_version": CONTRACT_VERSION, "status": "research_validation_only", "best_epoch": best_epoch,
               "checkpoint_sha256": sha256_file(output / "best.pt"), "run_sha256": sha256_file(output / "run.json"),
               "last_epoch": history[-1]["epoch"], "last_checkpoint_sha256": sha256_file(output / "last.pt"),
               "last_validation": history[-1]["validation"],
               "dataset": identity, "validation": evaluate(model, val_loader, device), "baseline": baseline,
               "final_test_used": False, "runtime_eligible": False, "probability_calibrated": False,
               "local_target_domain_qualified": False, "training_seconds": time.perf_counter() - start}
    write_json(output / "quality.json", quality)
    return quality


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--human-root", default="ml/data/public/lenghu_sky8_human")
    p.add_argument("--output", required=True)
    p.add_argument("--variant", choices=["tiny", "small"], default="tiny")
    p.add_argument("--pair-tiny-augmentation", action="store_true", default=argparse.SUPPRESS,
                   help="Use the tiny model's post-initialization D4 stream across model widths")
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--learning-rate", type=float, default=0.001)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--learning-rate-schedule", choices=["fixed", "cosine"], default="fixed")
    p.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--cache", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--human-sampling", choices=["uniform", "contamination-balanced"], default="uniform")
    p.add_argument("--reserve-calibration", action="store_true", default=argparse.SUPPRESS,
                   help="Reserve the frozen E4 training episodes before caching or computing class weights")
    p.add_argument("--teacher-root")
    p.add_argument("--teacher-limit", type=int, default=4096)
    p.add_argument("--teacher-pool-seed", type=int, help="Freeze the teacher pool independently of the trial seed")
    p.add_argument("--teacher-expected-pool-sha256", help="Require the historical ordered teacher ID digest")
    p.add_argument("--teacher-weight", type=float, default=0.0)
    p.add_argument("--teacher-temperature", type=float, default=2.0)
    p.add_argument("--teacher-confidence", type=float, default=0.8)
    args = vars(p.parse_args())
    quality = train(args)
    print(json.dumps({"output": args["output"], "best_epoch": quality["best_epoch"], "status": quality["status"]}), flush=True)


if __name__ == "__main__":
    main()
