"""Evaluate three matched Lenghu teacher ablations on frozen validation episodes.

Run python -m ml.eval.coc_e1 ROOT with human-{17,18,19} and teacher-{17,18,19}
subdirectories. Only training outputs are read. No final-test inputs are needed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ml.coc.checkpoint import load_checkpoint
from ml.coc import CLASS_NAMES
from ml.data_pipeline.public_common import sha256_file
from ml.eval.cloud_segmentation_metrics import confusion_metrics
from ml.pipelines.finalize_coc_experiment import compare

SEEDS = (17, 18, 19)
POOL = "338fbea4207782974aae908d32d8726e53aa31185b5b4e9ba5cfe384ba097c96"
RECORDS = "8bd0ba0a0b0ad78f15b002ffbd60321a325d0a8f0c40ba0b9486b2bd9de97720"
RECIPE = {
    "variant": "tiny", "size": 128, "epochs": 12, "batch_size": 16, "learning_rate": 0.001,
    "threads": 4, "device": "cpu", "augment": True, "cache": True, "weight_decay": 1e-4,
    "learning_rate_schedule": "fixed", "human_sampling": "uniform",
}


def paired_interval(matrices, *, draws=10000, seed=17):
    """Pool confusion counts across seeds. Draw the same episodes for both arms."""
    # Dimensions are arm, seed, episode, truth and prediction.
    pooled = matrices.sum(axis=1)
    n = pooled.shape[1]
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=draws)
    resampled = np.einsum("de,aetp->adtp", weights, pooled)
    diagonal = resampled.diagonal(axis1=-2, axis2=-1)
    union = resampled.sum(axis=-1) + resampled.sum(axis=-2) - diagonal
    iou = np.divide(diagonal, union, out=np.full(union.shape, np.nan), where=union > 0)
    scores = np.nanmean(iou, axis=-1)
    differences = scores[1] - scores[0]
    return np.quantile(differences, [0.025, 0.975]).tolist()


def summarize(matrices):
    if matrices.shape[:2] != (2, len(SEEDS)) or matrices.shape[2] < 2:
        raise ValueError("Expected three matched pairs with multiple validation episodes")
    support = matrices.sum(axis=-1)
    if not np.all(support == support[0, 0]):
        raise ValueError("Validation class support differs within an episode")
    scores = [[confusion_metrics(trial.sum(axis=0))["mean_iou"] for trial in arm] for arm in matrices]
    deltas = np.subtract(scores[1], scores[0])
    pooled = [confusion_metrics(arm.sum(axis=(0, 1)))["mean_iou"] for arm in matrices]
    interval = paired_interval(matrices)
    return {
        "human_miou": scores[0], "teacher_miou": scores[1], "delta_by_seed": deltas.tolist(),
        "pooled_delta": pooled[1] - pooled[0], "paired_episode_95pct": interval,
        "passes": bool(np.all(deltas > 0) and interval[0] > 0),
    }


def check_visits(path):
    ids = json.loads((path / "teacher_selected_ids.json").read_text())
    if hashlib.sha256("\n".join(ids).encode()).hexdigest() != POOL:
        raise ValueError("Teacher selection does not match the frozen pool")
    visits = json.loads((path / "teacher_visits.json").read_text())
    history = json.loads((path / "history.json").read_text())
    if len(visits) != RECIPE["epochs"]:
        raise ValueError("Incomplete teacher visit history")
    seen = set()
    totals = dict.fromkeys(CLASS_NAMES, 0)
    for epoch, (visit, row) in enumerate(zip(visits, history, strict=True), 1):
        counts = visit["visit_counts_by_id"]
        # 767 human images, 48 batches, each paired with a full teacher batch.
        if (visit["epoch"] != epoch or row["epoch"] != epoch or len(counts) != 768
                or set(counts.values()) != {1} or not counts.keys() <= set(ids)):
            raise ValueError("Unexpected teacher samples in a training epoch")
        seen.update(counts)
        accepted = visit["accepted_pixels_by_class"]
        if (accepted != row["teacher_selected_pixels_by_class"]
                or sum(accepted.values()) != row["teacher_selected_pixels"]):
            raise ValueError("Teacher pixel totals disagree with training history")
        for name in CLASS_NAMES:
            totals[name] += accepted[name]
    return {"distinct_images": len(seen), "accepted_pixels": totals}


def read_trial(path, seed, teacher, *, human_sampling=RECIPE["human_sampling"],
               schedule=RECIPE["learning_rate_schedule"], weight_decay=RECIPE["weight_decay"],
               variant=RECIPE["variant"], size=RECIPE["size"]):
    run = json.loads((path / "run.json").read_text())
    recipe = RECIPE | {"seed": seed, "teacher_weight": 0.25 if teacher else 0.0,
                       "human_sampling": human_sampling, "learning_rate_schedule": schedule,
                       "weight_decay": weight_decay, "variant": variant, "size": size}
    if teacher:
        recipe.update(teacher_temperature=2.0, teacher_confidence=0.8, teacher_pool_seed=17)
        if run["teacher"]["selected_ids_sha256"] != POOL:
            raise ValueError("Teacher pool changed")
    if run["dataset"]["records_sha256"] != RECORDS or any(
            run["config"].get(k) != v for k, v in recipe.items()):
        raise ValueError(f"Unexpected Lenghu inputs or recipe in {path}")
    quality = json.loads((path / "quality.json").read_text())
    last = path / "last.pt"
    if sha256_file(last) != quality["last_checkpoint_sha256"]:
        raise ValueError("Final checkpoint digest mismatch")
    _, checkpoint = load_checkpoint(last)
    if (checkpoint["run_sha256"] != quality["run_sha256"]
            or checkpoint["epoch"] != quality["last_epoch"] or quality["last_epoch"] != recipe["epochs"]
            or any(checkpoint[key] != recipe[key] for key in ("variant", "size"))):
        raise ValueError("Final checkpoint is incomplete or belongs to another run")
    return quality


def evaluate(root):
    receipts = []
    trials = []
    for seed in SEEDS:
        paths = [root / f"{arm}-{seed}" for arm in ("human", "teacher")]
        receipt = compare(*paths)
        receipt["teacher_visits"] = check_visits(paths[1])
        receipts.append(receipt)
        trials.append([read_trial(path, seed, i == 1) for i, path in enumerate(paths)])
    for arm in ("baseline", "candidate"):
        source = receipts[0][arm]["source_evidence"]
        for receipt in receipts[1:]:
            evidence = receipt[arm]["source_evidence"]
            if any(evidence[key] != source[key] for key in ("versions", "computation_sha256")):
                raise ValueError("Training implementation changed between seeds")
    episodes = sorted(trials[0][0]["validation"]["by_episode"])
    result = {"seeds": SEEDS, "episodes": episodes, "pool_sha256": POOL,
              "bootstrap": {"unit": "paired episode", "draws": 10000, "seed": 17},
              "final_test_used": False, "runtime_eligible": False, "pairs": receipts}
    for key in ("validation", "last_validation"):
        rows = []
        for pair in trials:
            arms = []
            for quality in pair:
                report = quality[key]
                if sorted(report["by_episode"]) != episodes:
                    raise ValueError("Validation episode mismatch")
                counts = np.array([report["by_episode"][e]["confusion_matrix"] for e in episodes])
                if not np.array_equal(counts.sum(axis=0), report["overall"]["confusion_matrix"]):
                    raise ValueError("Episode counts disagree with the reported total")
                arms.append(counts)
            rows.append(arms)
        result[key] = summarize(np.swapaxes(rows, 0, 1))
    result["both_checkpoints_pass"] = result["validation"]["passes"] and result["last_validation"]["passes"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.root), indent=2, allow_nan=False))
