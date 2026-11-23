"""Fine-tune a research COC checkpoint on explicitly adjudicated local training masks.

The command uses only role=train records. It never selects an epoch using local
or public holdouts, exports a live bundle, or claims improved target accuracy.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import math
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

from ml.coc import CLASS_NAMES, CONTRACT_VERSION, IGNORE_INDEX
from ml.coc.checkpoint import load_checkpoint
from ml.coc.geometry import make_plan, prepare_views
from ml.coc.provenance import capture_sources
from ml.data_pipeline.public_common import sha256_file, write_json
from ml.models.cloud_losses import masked_cross_entropy


class LocalTileDataset(Dataset):
    """Native square views, with human ignore and ROI exclusion kept categorical.

    Overlapping source pixels may participate in more than one training tile;
    tile-pixel counts are optimization support, not unique area measurements.
    """

    def __init__(self, records, size):
        self.items = []
        self.plans = []
        self.native_counts = np.zeros(3, dtype=np.int64)
        self.training_counts = np.zeros(3, dtype=np.int64)
        for record in records:
            if record.get("role") != "train":
                raise ValueError("Local adaptation accepts explicit train-role records only")
            rgb, mask, roi = record["image"], record["mask"], record["roi"]
            if (rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3
                    or mask.shape != rgb.shape[:2] or roi.shape != mask.shape
                    or roi.dtype != bool or not np.isin(mask, [0, 1, 2, IGNORE_INDEX]).all()):
                raise ValueError("Local arrays must preserve native RGB/mask/independent-ROI geometry")
            target = np.where(roi, mask, IGNORE_INDEX).astype(np.uint8)
            self.native_counts += np.bincount(target[target != IGNORE_INDEX], minlength=3)
            plan = make_plan(rgb.shape[1], rgb.shape[0], size, mode="tiles")
            images = prepare_views(rgb, plan)
            self.plans.append({"sample_id": record["sample_id"], "geometry": plan})
            for index, view in enumerate(plan["views"]):
                left, top, right, bottom = view["crop"]
                if right - left != bottom - top:
                    raise ValueError("Local training views must be square without aspect distortion")
                tiled_mask = np.asarray(Image.fromarray(target[top:bottom, left:right]).resize(
                    (size, size), Image.Resampling.NEAREST)).astype(np.int64)
                keep = tiled_mask != IGNORE_INDEX
                if keep.any():
                    self.training_counts += np.bincount(tiled_mask[keep], minlength=3)
                    self.items.append((torch.from_numpy(images[index].copy()),
                                       torch.from_numpy(tiled_mask.copy())))
        if not self.items:
            raise ValueError("No adjudicated in-ROI pixels survive the training geometry")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def _positive_integer(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _device(requested):
    if requested == "cpu":
        return "cpu"
    if requested == "cuda" and torch.cuda.is_available():
        return "cuda"
    if requested == "mps" and torch.backends.mps.is_available():
        return "mps"
    raise ValueError(f"Requested training device unavailable: {requested}")


def adapt(config):
    """Run a fixed-epoch train-only experiment; return its unqualified receipt."""
    from ml.coc.local_data import load_local_dataset

    config = dict(config)
    for name in ("epochs", "batch_size", "threads"):
        _positive_integer(config[name], name)
    learning_rate = config["learning_rate"]
    if (isinstance(learning_rate, bool) or not isinstance(learning_rate, (float, int))
            or not math.isfinite(learning_rate) or learning_rate <= 0):
        raise ValueError("learning_rate must be finite and positive")
    if type(config["seed"]) is not int or config["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    output = Path(config["output"])
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Use a fresh immutable adaptation output directory")
    base_hash = sha256_file(config["checkpoint"])
    base_run = Path(config["checkpoint"]).parent / "run.json"
    if not base_run.is_file():
        raise ValueError("Base checkpoint must be bound to its existing run.json")
    base_run_hash = sha256_file(base_run)
    model, state = load_checkpoint(config["checkpoint"])
    if sha256_file(config["checkpoint"]) != base_hash or sha256_file(base_run) != base_run_hash:
        raise ValueError("Base checkpoint identity changed while loading")
    if state.get("run_sha256") != base_run_hash:
        raise ValueError("Base checkpoint must be bound to its existing run.json")
    root = Path(config["local_root"])
    local_hashes = {name: sha256_file(root / name) for name in ("dataset.json", "records.jsonl")}
    approved = load_local_dataset(config["local_root"], roles={"train"}, require_approved=True)
    if any(sha256_file(root / name) != digest for name, digest in local_hashes.items()):
        raise ValueError("Local dataset identity changed while loading")
    rejected_ids = [row["sample_id"] for row in approved if row.get("review", {}).get("disposition") == "rejected"]
    records = [row for row in approved if row["sample_id"] not in rejected_ids]
    if not records:
        raise ValueError("No explicitly approved train-role local samples")
    if any(row.get("training_approved") is not True for row in records):
        raise ValueError("Each adaptation record requires explicit training approval")
    dataset = LocalTileDataset(records, state["size"])
    torch.set_num_threads(config["threads"])
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.use_deterministic_algorithms(True)
    device = _device(config["device"])
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(config["seed"]))
    output.mkdir(parents=True, exist_ok=True)
    source_root = Path(__file__).resolve().parents[2]
    sources = [source_root / name for name in ["ml/train/adapt_cloud_segmentation.py",
        "ml/coc/local_data.py", "ml/coc/geometry.py", "ml/coc/checkpoint.py", "ml/coc/provenance.py",
        "ml/coc/__init__.py", "ml/models/cloud_classifier.py", "ml/models/cloud_losses.py",
        "ml/data_pipeline/public_common.py"]]
    # Preserve scalar/file provenance without serializing loaded image arrays.
    identities = [row["record"] if "record" in row else
                  {key: value for key, value in row.items() if not isinstance(value, np.ndarray)}
                  for row in records]
    run = {
        "contract_version": CONTRACT_VERSION, "task": "local_cloud_segmentation_adaptation",
        "created_at": datetime.now(timezone.utc).isoformat(), "config": config, "device": device,
        "class_order": list(CLASS_NAMES), "base_checkpoint_sha256": base_hash,
        "base_run_sha256": base_run_hash,
        "local_dataset_sha256": local_hashes["dataset.json"],
        "local_records_sha256": local_hashes["records.jsonl"],
        "training_records": identities, "source_images": len(records), "training_tiles": len(dataset),
        "rejected_input_ids_excluded_from_training": rejected_ids,
        "distinct_split_groups": len({row["split_group"] for row in records}),
        "distinct_source_ancestors": len({row["ancestor_id"] for row in records}),
        "native_labeled_pixel_counts_before_tiling": dataset.native_counts.tolist(),
        "training_tile_pixel_counts_including_overlap": dataset.training_counts.tolist(),
        "training_views": dataset.plans, "input_geometry": "coc-view-geometry-v1/tiles",
        "versions": {name: version(name) for name in ("torch", "numpy", "pillow")},
        "source_sha256": {str(path.relative_to(source_root)): sha256_file(path) for path in sources},
        "selection": "fixed epochs; last checkpoint only; no validation selection",
        "public_holdouts_used": False, "final_test_used": False,
        "runtime_eligible": False, "promotion_status": "research",
        "probability_calibrated": False, "local_target_domain_qualified": False,
        "limitations": ["Training losses are not target-camera accuracy.",
            "No held-out evaluation or calibration is performed by this command.",
            "Local-only fine-tuning can forget source-domain behavior; compare on separate frozen groups.",
            "Square tiles preserve aspect ratio but do not remove fisheye/site/rendering domain shift.",
            "No export or live deployment; existing live bundles retain their original contracts."],
    }
    write_json(output / "run.json", run)
    capture_sources(output, sources, source_root)
    history = []
    start = time.perf_counter()
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        loss_sum, valid_pixels = 0.0, 0
        for image, target in loader:
            image, target = image.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = masked_cross_entropy(model(image), target)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite adaptation loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            count = int((target != IGNORE_INDEX).sum().item())
            loss_sum += float(loss.detach().item()) * count
            valid_pixels += count
        record = {"epoch": epoch, "training_partial_cross_entropy": loss_sum / valid_pixels,
                  "training_pixels_including_overlap": valid_pixels,
                  "elapsed_seconds": time.perf_counter() - start}
        history.append(record)
        write_json(output / "history.json", history)
        print(json.dumps(record), flush=True)
    if sha256_file(config["checkpoint"]) != base_hash:
        raise ValueError("Base checkpoint changed during adaptation")
    if sha256_file(base_run) != run["base_run_sha256"]:
        raise ValueError("Base training identity changed during adaptation")
    if any(sha256_file(root / name) != digest for name, digest in local_hashes.items()):
        raise ValueError("Local dataset identity changed during adaptation")
    # Recheck bound image/mask/ROI hashes immediately before emitting a candidate.
    load_local_dataset(config["local_root"], roles={"train"}, require_approved=True)
    if any(sha256_file(root / name) != digest for name, digest in local_hashes.items()):
        raise ValueError("Local dataset identity changed during final asset verification")
    if any(sha256_file(source_root / name) != digest for name, digest in run["source_sha256"].items()):
        raise ValueError("Adaptation source code changed during the experiment")
    checkpoint = {"contract_version": CONTRACT_VERSION, "class_order": list(CLASS_NAMES),
        "size": state["size"], "variant": state["variant"], "epoch": config["epochs"],
        "state_dict": model.cpu().state_dict(), "run_sha256": sha256_file(output / "run.json"),
        "training_task": "local_adaptation", "input_geometry": "coc-view-geometry-v1/tiles",
        "runtime_eligible": False, "local_target_domain_qualified": False}
    temporary = output / "last.pt.tmp"
    torch.save(checkpoint, temporary)
    temporary.replace(output / "last.pt")
    receipt = {"contract_version": CONTRACT_VERSION, "status": "research_adaptation_unvalidated",
        "checkpoint_sha256": sha256_file(output / "last.pt"),
        "run_sha256": sha256_file(output / "run.json"), "epochs": config["epochs"],
        "source_images": len(records), "training_tiles": len(dataset),
        "rejected_input_ids_excluded_from_training": rejected_ids,
        "distinct_split_groups": run["distinct_split_groups"],
        "distinct_source_ancestors": run["distinct_source_ancestors"],
        "final_training_partial_cross_entropy": history[-1]["training_partial_cross_entropy"],
        "selection": run["selection"], "public_holdouts_used": False, "final_test_used": False,
        "runtime_eligible": False, "promotion_status": "research", "probability_calibrated": False,
        "local_target_domain_qualified": False, "input_geometry": run["input_geometry"],
        "limitations": run["limitations"]}
    write_json(output / "quality.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Base research checkpoint with bound run.json")
    parser.add_argument("--local-root", required=True, help="Human-adjudicated local dataset")
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    print(json.dumps(adapt(vars(parser.parse_args()))))


if __name__ == "__main__":
    main()
