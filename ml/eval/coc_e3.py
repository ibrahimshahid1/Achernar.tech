"""Compare the frozen Lenghu E3 optimizer grid on saved validation reports.

Run python -m ml.eval.coc_e3 ROOT. Each of the five recipe names in RECIPES
is followed by -17, -18 or -19 in a trial directory name. Add --replay with
the JSON from coc_geometry_audit to check both endpoints independently and
compute stratified losses and intervals. No test data or model exports.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from ml.eval.cloud_segmentation_metrics import confusion_metrics
from ml.data_pipeline.public_common import sha256_file
from ml.eval.coc_e1 import RECIPE, RECORDS, SEEDS, paired_interval
from ml.eval.coc_geometry_audit import ZONES, check_geometry
from ml.eval.coc_e2 import (
    CHECKPOINTS, CONFIDENT_ERRORS, DRAWS_PER_EPOCH, _human_exposure, _read_case,
)

RECIPES = {
    "fixed": ("fixed", 1e-4),
    "cosine-1e-4": ("cosine", 1e-4),
    "cosine-1e-2": ("cosine", 1e-2),
    "cosine-5e-2": ("cosine", 5e-2),
    "cosine-1e-1": ("cosine", 1e-1),
}
NLL = "unweighted_partial_cross_entropy"


def check_rates(optimizer, history, schedule, decay, *, draws_per_epoch=DRAWS_PER_EPOCH):
    """Check each rate against the closed form, independent of PyTorch's recursion."""
    steps = math.ceil(draws_per_epoch / RECIPE["batch_size"])
    budget = steps * RECIPE["epochs"]
    initial = RECIPE["learning_rate"]
    expected = {"type": "AdamW", "learning_rate": initial, "weight_decay": decay,
                "learning_rate_schedule": schedule, "schedule_unit": "optimizer_update",
                "updates_per_epoch": steps, "total_updates": budget}
    if optimizer != expected or len(history) != RECIPE["epochs"]:
        raise ValueError("Optimizer or update budget differs from the E3 design")
    for epoch, row in enumerate(history):
        rates = row["learning_rates_by_update"]
        if len(rates) != steps or row["learning_rate"] != rates[0]:
            raise ValueError("Incomplete or inconsistent update rates")
        for offset, actual in enumerate([*rates, row["next_learning_rate"]]):
            i = epoch * steps + offset
            want = initial if schedule == "fixed" else initial * (1 + math.cos(math.pi * i / budget)) / 2
            if not math.isclose(actual, want, rel_tol=1e-10, abs_tol=1e-16):
                raise ValueError(f"Unexpected learning rate at update {i}")
    if schedule == "cosine" and history[-1]["next_learning_rate"] != 0.0:
        raise ValueError("Cosine schedule must end at zero")


def _invariants(run):
    config = {k: v for k, v in run["config"].items()
              if k not in {"weight_decay", "learning_rate_schedule", "output", "seed"}}
    return {k: v for k, v in run.items() if k not in {"created_at", "optimizer", "config"}} | {"config": config}


def _score(rows):
    counts = np.sum([row["confusion_matrix"] for row in rows], axis=0)
    summary = confusion_metrics(counts)
    return {
        "confusion_matrix": summary["confusion_matrix"], "mean_iou": summary["mean_iou"],
        "cloud_recall": summary["per_class"]["cloud"]["recall"],
        "contamination_recall": summary["per_class"]["contamination"]["recall"],
        "contamination_precision": summary["per_class"]["contamination"]["precision"],
        CONFIDENT_ERRORS: sum(row[CONFIDENT_ERRORS] for row in rows) if CONFIDENT_ERRORS in rows[0] else None,
    }


def _pool(reports):
    result = _score([r["overall"] for r in reports])
    # The matched reports have identical human label support. Equal seed
    # weights therefore also give the pooled, per-labeled-pixel mean loss.
    result["nll"] = math.fsum(r[NLL] for r in reports) / len(reports)
    return result


def _delta(ref, candidate):
    return {key: candidate[key] - value if value is not None and candidate[key] is not None else None
            for key, value in ref.items() if key != "confusion_matrix"}


def _stratum(pair):
    ref, candidate = (_score(rows) for rows in pair)
    if "nll_sum" in pair[0][0]:
        for group, score in zip(pair, (ref, candidate), strict=True):
            support = int(np.sum(score["confusion_matrix"]))
            score["nll"] = math.fsum(row["nll_sum"] for row in group) / support if support else None
    return {"fixed": ref, "candidate": candidate, "delta": _delta(ref, candidate)}


def _attach_losses(report, replay, cases, checkpoint):
    """Require a matching checkpoint and independently reconcile every group."""
    images = replay["by_image"]
    if (replay["sha256"] != checkpoint["sha256"] or replay["epoch"] != checkpoint["epoch"]
            or replay["episode_disagreements"] or set(images) != {row["sample_id"] for row in cases}):
        raise ValueError("Replay checkpoint, episode counts or validation sample roster changed")
    for partition, field in (("by_episode", "episode"), ("by_camera_era", "adapter_era")):
        groups = report[partition]
        if set(groups) != {row[field] for row in cases}:
            raise ValueError("Unknown replay stratum")
        for group, score in groups.items():
            members = [images[row["sample_id"]] for row in cases if row[field] == group]
            zones = [image[zone] for image in members for zone in ZONES]
            counts = np.sum([zone["confusion_matrix"] for zone in zones], axis=0)
            if (not np.array_equal(counts, score["confusion_matrix"]) or
                    (CONFIDENT_ERRORS in score and
                     sum(zone[CONFIDENT_ERRORS] for zone in zones) != score[CONFIDENT_ERRORS])):
                raise ValueError("Replayed predictions disagree with validation counts")
            if any(not math.isfinite(m["nll_sum"]) or m["nll_sum"] < 0 for m in members):
                raise ValueError("Invalid replay losses")
            score["nll_sum"] = math.fsum(m["nll_sum"] for m in members)
    nll = math.fsum(m["nll_sum"] for m in images.values()) / np.sum(report["overall"]["confusion_matrix"])
    if (not math.isclose(nll, replay["nll"], rel_tol=0, abs_tol=1e-10)
            or not math.isclose(nll, report[NLL], rel_tol=0, abs_tol=1e-6)):
        raise ValueError("Replayed NLL disagrees with reported validation loss")
    return float(abs(nll - report[NLL]))


def _loss_interval(pair, episodes, matrices):
    # Same cluster draws as the paired mIoU interval. Weight each repeated
    # episode by its annotated pixels, never by the number of images.
    losses = np.array([[[r["by_episode"][ep]["nll_sum"] for ep in episodes]
                        for r in group] for group in pair])
    support = matrices[0].sum(axis=(0, 2, 3))
    n = len(episodes)
    weights = np.random.default_rng(17).multinomial(n, np.full(n, 1 / n), size=10000)
    denominator = weights @ support
    if np.any(denominator == 0):
        raise ValueError("No labeled pixels in an episode resample")
    differences = (weights @ (losses[1] - losses[0]).sum(axis=0)) / denominator
    return np.quantile(differences, [0.025, 0.975]).tolist()


def compare_checkpoints(baseline, candidate):
    """Preserve seed pairing and resample whole episodes across both recipes."""
    pair = [baseline, candidate]
    if any(len(group) != len(SEEDS) for group in pair):
        raise ValueError("E3 requires three matched seeds")
    strata = {}
    for key in ("by_episode", "by_camera_era"):
        names = sorted(baseline[0][key])
        if any(sorted(report[key]) != names for group in pair for report in group):
            raise ValueError("Unmatched E3 strata")
        strata[key] = {name: _stratum([[r[key][name] for r in group] for group in pair]) for name in names}
    episodes = list(strata["by_episode"])
    matrices = np.asarray([[[r["by_episode"][ep]["confusion_matrix"] for ep in episodes]
                            for r in group] for group in pair], dtype=np.int64)
    if not np.all(matrices.sum(axis=-1) == matrices[0, 0].sum(axis=-1)):
        raise ValueError("E3 episode label support changed")
    if "nll_sum" in baseline[0]["by_episode"][episodes[0]]:
        strata["nll_delta_paired_episode_95pct"] = _loss_interval(pair, episodes, matrices)
    ref, trial = map(_pool, pair)
    delta = _delta(ref, trial)
    if not math.isfinite(delta["nll"]):
        raise ValueError("Invalid validation loss")
    return {
        "fixed": ref, "candidate": trial, "delta": delta,
        "by_seed": {seed: {"fixed": _pool([a]), "candidate": _pool([b]),
                           "delta": _delta(_pool([a]), _pool([b]))}
                    for seed, a, b in zip(SEEDS, baseline, candidate, strict=True)},
        "miou_delta_paired_episode_95pct": paired_interval(matrices),
        "criteria_met": delta["mean_iou"] >= 0 and delta["nll"] < 0, **strata,
    }


def choose_recipe(comparisons):
    """Rank qualifying last-epoch candidates without using selected checkpoints."""
    eligible = [name for name, result in comparisons.items() if result["last"]["criteria_met"]]
    if not eligible:
        return "fixed"
    return min(eligible, key=lambda name: (comparisons[name]["last"]["candidate"]["nll"],
                                           -comparisons[name]["last"]["candidate"]["mean_iou"],
                                           RECIPES[name][1]))


def evaluate(root, replay_path=None):
    reference = None
    artifacts, reports = {}, {}
    evidence = {"verified": False}
    if replay_path is not None:
        replay = json.loads(replay_path.read_text())
        assignments = check_geometry(replay["geometry"], replay["content_masks_sha256"])
        expected = {f"{root.name}/{name}-{seed}" for name in RECIPES for seed in SEEDS}
        if (replay["records_sha256"] != RECORDS or replay["split"] != "validation"
                or replay["final_test_used"] is not False or replay["assignments_sha256"] != assignments
                or set(replay["runs"]) != expected):
            raise ValueError("Unmatched validation replay")
        evidence = {"verified": True, "sha256": sha256_file(replay_path),
                    "assignments_sha256": assignments, "device": replay["device"],
                    "torch": replay["torch"], "max_absolute_nll_delta": 0.0}
    for name, (schedule, decay) in RECIPES.items():
        artifacts[name], reports[name] = {}, []
        for seed in SEEDS:
            path = root / f"{name}-{seed}"
            run, quality, history, receipt = _read_case(
                path, seed, False, "uniform", schedule=schedule, weight_decay=decay)
            _human_exposure(run, history)
            if any(row["teacher_selected_pixels"] != 0 or row["teacher_kl_batch_mean"] is not None
                   for row in history):
                raise ValueError("E3 is human-only")
            check_rates(run["optimizer"], history, schedule, decay)
            signature = (_invariants(run), receipt["source_evidence"]["versions"],
                         receipt["source_evidence"]["computation_sha256"])
            if reference is None:
                reference = signature
            if signature != reference:
                raise ValueError(f"Unmatched source, environment, data or recipe in {path}")
            if replay_path is not None:
                checks = replay["runs"][f"{root.name}/{path.name}"]
                for cp, key in CHECKPOINTS.items():
                    delta = _attach_losses(quality[key], checks["best" if cp == "selected" else "last"],
                                           replay["geometry"], receipt["checkpoints"][cp])
                    evidence["max_absolute_nll_delta"] = max(evidence["max_absolute_nll_delta"], delta)
            artifacts[name][seed] = receipt
            reports[name].append(quality)
    comparisons = {
        name: {cp: compare_checkpoints([r[key] for r in reports["fixed"]], [r[key] for r in group])
               for cp, key in CHECKPOINTS.items()}
        for name, group in reports.items() if name != "fixed"
    }
    return {"design": "IBR-79 E3 v1", "status": "completed_validation_comparison",
            "primary_checkpoint": "last", "secondary_checkpoint": "selected",
            "decision_rule": "Final mIoU >= fixed and NLL < fixed. Rank by NLL, descending mIoU, then decay.",
            "research_recipe": choose_recipe(comparisons), "recipes": RECIPES, "seeds": SEEDS,
            "bootstrap": {"unit": "paired validation episode", "draws": 10000, "seed": 17},
            "dataset": reports["fixed"][0]["dataset"], "artifacts": artifacts, "comparisons": comparisons,
            "checkpoint_replay": evidence, "final_test_used": False, "runtime_eligible": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--replay", type=Path, help="Validate with the independent geometry replay receipt")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.root, args.replay), allow_nan=False, indent=2))
