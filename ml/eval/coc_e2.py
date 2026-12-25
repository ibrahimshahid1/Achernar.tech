"""Evaluate E2 contamination sampling against paired E1 validation runs.

Run python -m ml.eval.coc_e2 E1_ROOT E2_ROOT. Each root contains human-{17,18,19}
and teacher-{17,18,19}. By default the evaluator reads saved research artifacts
only. Pass --training-root to reconstruct pixel exposure on the training split.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from ml.coc import CLASS_NAMES, CONTRACT_VERSION, IGNORE_INDEX
from ml.coc.checkpoint import load_checkpoint
from ml.data_pipeline.public_common import sha256_file
from ml.eval.cloud_segmentation_metrics import confusion_metrics
from ml.eval.coc_e1 import POOL, RECIPE, SEEDS, check_visits, paired_interval, read_trial
from ml.pipelines.finalize_coc_experiment import source_evidence


ARMS = {"human": "primary", "teacher": "secondary"}
SAMPLING = {"e1": "uniform", "e2": "contamination-balanced"}
CHECKPOINTS = {"selected": "validation", "last": "last_validation"}
TARGET_EPISODES = ("lenghu-episode:2019-12-19", "lenghu-episode:2024-07-14")
CAMERA_ERAS = {"before_geometry_change", "after_geometry_change"}
CONFIDENCE_THRESHOLD = 0.8
DRAWS_PER_EPOCH = 767
CLOUD = CLASS_NAMES.index("cloud")
CONTAMINATION = CLASS_NAMES.index("contamination")
SKY = CLASS_NAMES.index("sky")
CONFIDENT_ERRORS = "confident_contamination_to_sky_pixels"
SUPPORT_KEYS = ("image_count", "images_with_labels", "total_pixel_count",
                "labeled_pixel_count", "ignored_pixel_count")


def _read_json(path):
    return json.loads(path.read_text())


def _support(report, *, diagnostics):
    if (report["class_order"] != list(CLASS_NAMES) or report["ignore_index"] != IGNORE_INDEX
            or report["confusion_orientation"] != "rows=truth, columns=prediction"
            or (diagnostics and report["max_softmax_diagnostic_threshold"] != CONFIDENCE_THRESHOLD)):
        raise ValueError("Unexpected validation ontology or diagnostic threshold")
    if set(report["by_camera_era"]) != CAMERA_ERAS or len(report["by_episode"]) < 2:
        raise ValueError("Unexpected validation strata")

    def support(row, confident=False):
        counts = np.asarray(row["confusion_matrix"])
        metrics = confusion_metrics(counts)
        if (any(type(row[key]) is not int or row[key] < 0 for key in SUPPORT_KEYS)
                or row["labeled_pixel_count"] != metrics["labeled_pixel_count"]
                or row["total_pixel_count"] != row["labeled_pixel_count"] + row["ignored_pixel_count"]
                or row["images_with_labels"] > row["image_count"]
                or any(row["per_class"][name]["support"] != metrics["per_class"][name]["support"]
                       for name in CLASS_NAMES)):
            raise ValueError("Validation support disagrees with reported confusion counts")
        if confident and (type(row[CONFIDENT_ERRORS]) is not int
                          or not 0 <= row[CONFIDENT_ERRORS] <= counts[CONTAMINATION, SKY]):
            raise ValueError("Invalid confident contamination-to-sky count")
        return [row[key] for key in SUPPORT_KEYS] + counts.sum(axis=-1).tolist()

    overall = report["overall"]
    signature = {"overall": support(overall, diagnostics)}
    for partition in ("by_episode", "by_camera_era"):
        rows = report[partition]
        confident = diagnostics and partition == "by_episode"
        signature[partition] = {key: support(row, confident) for key, row in rows.items()}
        if (not np.array_equal(np.sum([row["confusion_matrix"] for row in rows.values()], axis=0),
                               overall["confusion_matrix"])
                or any(sum(row[key] for row in rows.values()) != overall[key] for key in SUPPORT_KEYS)
                or (confident and sum(row[CONFIDENT_ERRORS] for row in rows.values()) != overall[CONFIDENT_ERRORS])):
            raise ValueError(f"Validation {partition} counts disagree with the reported total")
    return signature


def _read_case(path, seed, teacher, sampling, *, schedule="fixed", weight_decay=RECIPE["weight_decay"],
               variant=RECIPE["variant"], size=RECIPE["size"]):
    run = _read_json(path / "run.json")
    quality = read_trial(path, seed, teacher, human_sampling=sampling, schedule=schedule,
                         weight_decay=weight_decay, variant=variant, size=size)
    run_sha = sha256_file(path / "run.json")
    if (run["contract_version"] != CONTRACT_VERSION or run["class_order"] != list(CLASS_NAMES)
            or run["task"] != "cloud_segmentation" or run["device"] != RECIPE["device"]
            or run["final_test_used"] is not False or run["runtime_eligible"] is not False
            or (run["teacher"] is not None) != teacher or quality["contract_version"] != CONTRACT_VERSION
            or quality["status"] != "research_validation_only" or quality["final_test_used"] is not False
            or quality["runtime_eligible"] is not False or quality["run_sha256"] != run_sha
            or quality["dataset"] != run["dataset"] or quality["baseline"] != run["baseline"]
            or quality["checkpoint_sha256"] != sha256_file(path / "best.pt")):
        raise ValueError(f"Comparison requires bound validation-only research artifacts in {path}")
    _, best = load_checkpoint(path / "best.pt")
    if (best["run_sha256"] != run_sha or best["epoch"] != quality["best_epoch"]
            or any(best[key] != run["config"][key] for key in ("variant", "size"))):
        raise ValueError(f"Selected checkpoint metadata differs from run in {path}")
    evidence = source_evidence(path, run)
    if evidence["capture_timing"] != "before_optimization":
        raise ValueError(f"Training source snapshot timing differs from frozen design in {path}")
    history = _read_json(path / "history.json")
    epochs = [row["epoch"] for row in history]
    if epochs != list(range(1, RECIPE["epochs"] + 1)):
        raise ValueError(f"Incomplete epoch history in {path}")
    losses = [row["validation"]["unweighted_partial_cross_entropy"] for row in history]
    if (any(not math.isfinite(loss) or loss < 0 for loss in losses)
            or (schedule == "fixed" and any(row[key] != RECIPE["learning_rate"] for row in history
                                            for key in ("learning_rate", "next_learning_rate")))
            or quality["best_epoch"] != losses.index(min(losses)) + 1
            or quality["validation"] != history[quality["best_epoch"] - 1]["validation"]
            or quality["last_validation"] != history[-1]["validation"]):
        raise ValueError(f"Checkpoint selection, metrics or schedule differs from epoch history in {path}")
    reference = _support(run["baseline"]["metrics"], diagnostics=False)
    if (reference["overall"][0] != run["validation_images"]
            or len(reference["by_episode"]) != run["dataset"]["group_counts"]["validation"]
            or any(_support(quality[key], diagnostics=True) != reference for key in CHECKPOINTS.values())):
        raise ValueError(f"Validation annotation support differs from the run's constant baseline in {path}")
    if (run["dataset"]["asset_verification_splits"] != ["train", "validation"]
            or run["dataset"]["assets_verified"] is not True):
        raise ValueError(f"Unexpected dataset verification scope in {path}")
    receipt = {"directory": str(path), "run_sha256": run_sha, "source_evidence": evidence,
               "quality_sha256": sha256_file(path / "quality.json"),
               "history_sha256": sha256_file(path / "history.json"),
               "checkpoints": {
                   "selected": {"epoch": best["epoch"], "sha256": quality["checkpoint_sha256"]},
                   "last": {"epoch": quality["last_epoch"], "sha256": quality["last_checkpoint_sha256"]},
               }}
    return run, quality, history, receipt


def _human_exposure(run, history):
    sampling = run["human_sampling"]
    mode = run["config"]["human_sampling"]
    qualifying = sampling["contamination_bearing_episodes"]
    balanced = mode == SAMPLING["e2"]
    if (sampling["mode"] != mode or sampling["training_draws_per_epoch"] != DRAWS_PER_EPOCH
            or run["training_images"] != DRAWS_PER_EPOCH
            or bool(qualifying) != balanced or qualifying != sorted(set(qualifying))):
        raise ValueError("Human sampling metadata differs from frozen draw budget or design")
    exposure = {"mode": mode, "with_replacement": balanced, "declared_draws_per_epoch": DRAWS_PER_EPOCH,
                "contamination_bearing_training_episodes": qualifying,
                "per_epoch_episode_visits_logged": balanced}
    if balanced:
        total = Counter()
        by_epoch = []
        for row in history:
            counts = row["human_training_visits_by_episode"]
            if (any(not key or type(n) is not int or n <= 0 for key, n in counts.items())
                    or sum(counts.values()) != DRAWS_PER_EPOCH
                    or counts.keys() & run["baseline"]["metrics"]["by_episode"].keys()):
                raise ValueError("Unexpected human sampling visits in a training epoch")
            total.update(counts)
            by_epoch.append({"epoch": row["epoch"], "draws": sum(counts.values()),
                             "draws_from_qualifying_episodes": sum(counts.get(k, 0) for k in qualifying)})
        exposure.update(epochs=by_epoch, observed_episode_visits=dict(sorted(total.items())))
    elif any("human_training_visits_by_episode" in row for row in history):
        raise ValueError("Uniform baseline has unexpected weighted sampling records")
    return exposure


def _matched_runs(runs):
    # The same arm may vary only its seed, output path and assigned sampler.
    def normalized(config):
        return {key: value for key, value in config.items()
                if key not in ("seed", "output", "human_sampling")}

    for arm in ARMS:
        reference = normalized(runs["e1", arm, SEEDS[0]]["config"])
        for experiment in SAMPLING:
            for seed in SEEDS:
                run = runs[experiment, arm, seed]
                if normalized(run["config"]) != reference:
                    raise ValueError(f"Unmatched training configuration in {experiment}/{arm}-{seed}")
                if run["teacher"] != runs["e1", arm, SEEDS[0]]["teacher"]:
                    raise ValueError(f"Unmatched teacher pool or supervision in {experiment}/{arm}-{seed}")
    arm_fields = {"config", "created_at", "human_sampling", "teacher"}
    baseline = runs["e1", "human", SEEDS[0]]
    common_config = {key: value for key, value in normalized(baseline["config"]).items()
                     if not key.startswith("teacher_")}
    for identifier, run in runs.items():
        for key in sorted((baseline.keys() | run.keys()) - arm_fields):
            if key not in baseline or key not in run or run[key] != baseline[key]:
                raise ValueError(f"Unmatched data, execution or provenance field {key} in {identifier}")
        config = {key: value for key, value in normalized(run["config"]).items()
                  if not key.startswith("teacher_")}
        if config != common_config:
            raise ValueError(f"Unmatched training configuration across arms in {identifier}")


def _stratum_delta(counts, confident_errors):
    result = {}
    metrics = [confusion_metrics(matrix) for matrix in counts]
    for name, row, errors in zip(SAMPLING, metrics, confident_errors, strict=True):
        result[name] = {
            "confusion_matrix": row["confusion_matrix"], "mean_iou": row["mean_iou"],
            "contamination_recall": row["per_class"]["contamination"]["recall"],
            "cloud_recall": row["per_class"]["cloud"]["recall"],
            "contamination_to_sky_pixels": row["confusion_matrix"][CONTAMINATION][SKY],
            CONFIDENT_ERRORS: errors,
        }
    result["support_per_arm"] = {name: row["support"] for name, row in metrics[0]["per_class"].items()}
    result["e2_minus_e1"] = {
        key: result["e2"][key] - baseline if baseline is not None and result["e2"][key] is not None else None
        for key, baseline in result["e1"].items() if key != "confusion_matrix"
    }
    cloud_support = result["support_per_arm"]["cloud"]
    cloud_tp_delta = int(counts[1, CLOUD, CLOUD]) - int(counts[0, CLOUD, CLOUD])
    result["cloud_guardrail"] = ("missing_support" if not cloud_support else
                                 "regression" if 20 * cloud_tp_delta < -cloud_support else "within_limit")
    return result


def _summarize(reports, *, pooled):
    # reports are indexed by experiment and seed; counts retain each paired episode.
    def stratum(partition, name=None):
        rows = [[report[partition] if name is None else report[partition][name] for report in arm]
                for arm in reports]
        counts = np.array([[row["confusion_matrix"] for row in arm] for arm in rows], dtype=np.int64)
        if not np.all(counts.sum(axis=-1) == counts[0, 0].sum(axis=-1)):
            raise ValueError("Validation class support differs within a stratum")
        errors = [sum(row[CONFIDENT_ERRORS] for row in arm) if CONFIDENT_ERRORS in arm[0] else None
                  for arm in rows]
        return _stratum_delta(counts.sum(axis=1), errors)

    sample = reports[0][0]
    episodes = sorted(sample["by_episode"])
    result = {"overall": stratum("overall"),
              "by_camera_era": {name: stratum("by_camera_era", name) for name in sorted(CAMERA_ERAS)},
              "by_episode": {name: stratum("by_episode", name) for name in episodes}}
    if pooled:
        matrices = np.array([[[report["by_episode"][e]["confusion_matrix"] for e in episodes]
                              for report in arm] for arm in reports], dtype=np.int64)
        if np.all(matrices.sum(axis=(-2, -1)) > 0):
            result["pooled_miou_delta_paired_episode_95pct"] = paired_interval(matrices)
        else:
            result["pooled_miou_delta_paired_episode_95pct"] = None
    result["criteria"] = _criteria(result)
    return result


def _criteria(summary):
    overall = summary["overall"]
    overall_recall_gain = overall["e2_minus_e1"]["contamination_recall"]
    overall_recall = ("missing_support" if overall_recall_gain is None else
                      "met" if overall_recall_gain > 0 else "not_met")
    targets = {}
    for name in TARGET_EPISODES:
        episode = summary["by_episode"].get(name)
        if episode is None or not episode["support_per_arm"]["contamination"]:
            targets[name] = {"status": "missing_support"}
            continue
        delta = episode["e2_minus_e1"]
        recall_gain = delta["contamination_recall"] > 0
        confident_error_reduction = delta[CONFIDENT_ERRORS] < 0
        targets[name] = {"status": "met" if recall_gain and confident_error_reduction else "not_met",
                         "higher_contamination_recall": recall_gain,
                         "fewer_confident_contamination_to_sky_pixels": confident_error_reduction}
    guardrails = {partition: {name: row["cloud_guardrail"] for name, row in summary[partition].items()
                              if partition != "by_episode" or name not in TARGET_EPISODES}
                  for partition in ("by_camera_era", "by_episode")}
    missing = [name for name, status in guardrails["by_episode"].items() if status == "missing_support"]
    statuses = {overall_recall}
    statuses.update(row["status"] for row in targets.values())
    statuses.update(guardrails["by_camera_era"].values())
    if any(status == "regression" for status in guardrails["by_episode"].values()):
        statuses.add("regression")
    if statuses & {"not_met", "regression"}:
        outcome = "criteria_not_met"
    elif "missing_support" in statuses:
        outcome = "insufficient_support"
    else:
        outcome = "criteria_met"
    return {"outcome": outcome, "overall_contamination_recall": {
                "status": overall_recall, "e2_minus_e1": overall_recall_gain,
            },
            "target_episodes": targets, "cloud_guardrails": guardrails,
            "other_episodes_without_cloud_support": missing}


def _pixel_exposure(groups, pixels, roster, visits):
    """Replay sampler RNG, checking every epoch against the logged episode visits.

    D4 augmentation preserves label counts. Image-level draws were not logged,
    so distinguish this reconstruction from directly observed exposure.
    """
    import torch
    from ml.coc.data import contamination_balanced_weights

    weights, qualifying = contamination_balanced_weights(groups, pixels)
    if qualifying != roster:
        raise ValueError("Training masks disagree with the contamination episode roster")
    eligible = np.isin(groups, qualifying)

    def summarize(indices):
        batch = pixels[indices]
        return {"images": len(indices), "unique_images": len(set(indices)),
                "qualifying_episode_images": int(eligible[indices].sum()),
                "contamination_labeled_images": int((batch[:, CONTAMINATION] > 0).sum()),
                "class_pixels": batch.sum(axis=0).tolist(),
                "contamination_share": float(batch[:, CONTAMINATION].sum() / batch.sum()) if batch.sum() else None}

    replay = {}
    for seed, history in visits.items():
        rng = torch.Generator().manual_seed(seed)
        sampler = torch.utils.data.WeightedRandomSampler(weights, len(groups), replacement=True, generator=rng)
        replay[seed] = []
        for epoch, observed in enumerate(history, 1):
            draws = list(sampler)
            if dict(Counter(groups[i] for i in draws)) != observed:
                raise ValueError(f"Sampler replay differs from episode visits at seed {seed} epoch {epoch}")
            replay[seed].append({"epoch": epoch, **summarize(draws)})
    return {"source": "reconstructed training draws verified against logged episode visits",
            "torch": str(torch.__version__), "class_order": list(CLASS_NAMES),
            "training_episodes": len(set(groups)), "qualifying_episodes": len(qualifying),
            "uniform_per_epoch": summarize(list(range(len(groups)))),
            "balanced_expected_class_pixels_per_epoch": (np.average(pixels, weights=weights, axis=0)
                                                          * len(groups)).tolist(),
            "balanced_epochs_by_seed": replay}


def _training_audit(root, run, roster, visits):
    from ml.coc.data import HumanCloudDataset, inspect_human_dataset

    identity = inspect_human_dataset(root, verify_splits={"train"})
    if any(identity[k] != run["dataset"][k] for k in ("manifest_sha256", "records_sha256")):
        raise ValueError("Sampler replay requires the same human data as training")
    train = HumanCloudDataset(root, "train", RECIPE["size"])
    counts = train.pixel_counts_by_image()
    if len(train) != DRAWS_PER_EPOCH or counts.sum(axis=0).tolist() != run["training_pixel_counts"]:
        raise ValueError("Resized human training support changed")
    return _pixel_exposure([r["split_group"] for r in train.records], counts, roster, visits)


def evaluate(e1_root, e2_root, *, training_root=None):
    roots = {"e1": Path(e1_root), "e2": Path(e2_root)}
    runs, qualities, receipts, human_visits = {}, {}, {}, {}
    for experiment, sampling in SAMPLING.items():
        for arm in ARMS:
            for seed in SEEDS:
                key = (experiment, arm, seed)
                teacher = arm == "teacher"
                path = roots[experiment] / f"{arm}-{seed}"
                run, quality, history, receipt = _read_case(path, seed, teacher, sampling)
                exposure = _human_exposure(run, history)
                if teacher:
                    receipt["teacher_exposure"] = check_visits(path)
                    visits_path = path / "teacher_visits.json"
                    receipt["teacher_visits_sha256"] = sha256_file(visits_path)
                    if experiment == "e2" and _read_json(visits_path) != _read_json(
                            roots["e1"] / f"{arm}-{seed}" / "teacher_visits.json"):
                        raise ValueError(f"Teacher IDs or accepted class counts changed for seed {seed}")
                elif any(row["teacher_selected_pixels"] != 0 or row["teacher_kl_batch_mean"] is not None
                         for row in history):
                    raise ValueError(f"Unexpected teacher exposure in {path}")
                if experiment == "e2":
                    visits = [row["human_training_visits_by_episode"] for row in history]
                    if teacher and visits != human_visits[seed]:
                        raise ValueError(f"Human episode draws differ across E2 arms for seed {seed}")
                    human_visits[seed] = visits
                receipt["human_exposure"] = exposure
                runs[key], qualities[key], receipts[key] = run, quality, receipt
    _matched_runs(runs)
    source = receipts["e1", "human", SEEDS[0]]["source_evidence"]
    if any(receipt["source_evidence"][field] != source[field]
           for receipt in receipts.values() for field in ("computation_sha256", "versions")):
        raise ValueError("Training source or dependency versions changed")
    roster = receipts["e2", "human", SEEDS[0]]["human_exposure"]["contamination_bearing_training_episodes"]
    if any(receipt["human_exposure"]["contamination_bearing_training_episodes"] != roster
           for (experiment, _, _), receipt in receipts.items() if experiment == "e2"):
        raise ValueError("The qualifying human training episode roster changed between E2 runs")

    arms = {}
    for arm, role in ARMS.items():
        checkpoints = {}
        for checkpoint, key in CHECKPOINTS.items():
            reports = [[qualities[exp, arm, seed][key] for seed in SEEDS] for exp in SAMPLING]
            checkpoints[checkpoint] = {
                "pooled": _summarize(reports, pooled=True),
                "by_seed": {seed: _summarize([[reports[0][i]], [reports[1][i]]], pooled=False)
                            for i, seed in enumerate(SEEDS)},
            }
        outcomes = {name: row["pooled"]["criteria"]["outcome"] for name, row in checkpoints.items()}
        arms[arm] = {"role": role, "checkpoints": checkpoints, "outcome_by_checkpoint": outcomes,
                     "outcome_changes_between_checkpoints": len(set(outcomes.values())) > 1,
                     "criteria_met_at_both_checkpoints": all(x == "criteria_met" for x in outcomes.values()),
                     "artifacts": {exp: {seed: receipts[exp, arm, seed] for seed in SEEDS} for exp in SAMPLING}}

    audit = {}
    if training_root is not None:
        audit["training_pixel_exposure"] = _training_audit(
            training_root, runs["e2", "human", SEEDS[0]], roster, human_visits)
    return {**audit, "design": "IBR-79 E2 v1", "status": "completed_validation_comparison",
            "final_test_used": False, "runtime_eligible": False,
            "human_dataset": runs["e1", "human", SEEDS[0]]["dataset"],
            "seeds": SEEDS, "teacher_pool_sha256": POOL, "human_sampling": SAMPLING,
            "target_episodes": TARGET_EPISODES, "max_softmax_diagnostic_threshold": CONFIDENCE_THRESHOLD,
            "cloud_guardrail_pp": 5, "bootstrap": {"unit": "paired validation episode",
                                                   "metric": "pooled mIoU delta",
                                                   "draws": 10000, "seed": 17},
            "arms": arms, "primary_criteria_met_at_both_checkpoints": arms["human"]["criteria_met_at_both_checkpoints"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("e1_root", type=Path)
    parser.add_argument("e2_root", type=Path)
    parser.add_argument("--training-root", type=Path, help="Verify training data and reconstruct sampler exposure")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.e1_root, args.e2_root, training_root=args.training_root),
                     indent=2, allow_nan=False))
