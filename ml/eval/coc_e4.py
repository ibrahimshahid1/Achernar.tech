"""Evaluate frozen public E4 trials. No test, local, export or runtime path.

python -m ml.eval.coc_e4 --human-root HUMAN RUNS > assessment.json

RUNS contains fixed-{17,18,19} and cosine-{17,18,19}, trained with
--reserve-calibration. Report each model's scalar separately. A mean of
three ECE values is different from calibration of an ensemble prediction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import torch
from torch.utils.data import DataLoader

from ml.coc import CLASS_NAMES, IGNORE_INDEX
from ml.coc.calibration_split import calibration_split
from ml.coc.checkpoint import load_checkpoint
from ml.coc.data import HumanCloudDataset, inspect_human_dataset
from ml.data_pipeline.public_common import sha256_file
from ml.eval.coc_e1 import RECORDS, SEEDS
from ml.eval.coc_e2 import CAMERA_ERAS, CHECKPOINTS, _read_case
from ml.eval.coc_e3 import NLL, check_rates
from ml.eval.coc_temperature import (
    BINS, BOUNDS, COUNT, endpoints, episode_statistics, fit_temperature,
    paired_change, reliability, risk_coverage, score_pixels,
)


ARMS = ("fixed", "cosine")
TARGETS = ("lenghu-episode:2019-12-19", "lenghu-episode:2024-07-14")
SPLIT_SHA = "e040d50019187b59245393f027da9479e9c29c53c808d57a4e4337dd5f239eec"
FIT_COUNTS = [964009, 1206749, 195580]
E4_TRAINER_SHA = "ad690bb677802fa07b502398463d827da7eca2abe0cf35f3902552960bdbe90b"


def _role(root, split, ids=None):
    data = HumanCloudDataset(root, split, 128, cache=True, training_ids=ids)
    labels = np.stack([sample["mask"] for sample in data.cache])
    valid = labels != IGNORE_INDEX
    episodes, inv = np.unique([r["split_group"] for r in data.records], return_inverse=True)
    by_image = np.nonzero(valid)[0]
    y = labels[valid]
    if not np.isin(y, [0, 1, 2]).all() or len(np.unique(y)) != 3:
        raise ValueError("Invalid or unsupported calibration/validation labels")
    info = {"images": len(data), "episodes": episodes.tolist(),
            "labeled_by_class": np.bincount(y, minlength=3).tolist(),
            "ignored": int((~valid).sum())}
    return data, valid, y, inv[by_image], info


def _strata(data, valid, truth, episode, info):
    """The public-only strata frozen before launching the first E4 job."""
    eras = np.asarray([row["camera_era"] for row in data.records])
    if set(eras) != CAMERA_ERAS:
        raise ValueError("Unexpected validation camera era")
    strata = {"all": np.ones(len(truth), dtype=bool),
              "contamination": truth == 2, "other_labeled": truth != 2}
    pixel_eras = eras[np.nonzero(valid)[0]]
    strata.update({name: pixel_eras == name for name in sorted(CAMERA_ERAS)})
    for target in TARGETS:
        strata[target] = np.asarray(info["episodes"])[episode] == target
    return strata


def prepare(human):
    split = calibration_split(human)
    digest = hashlib.sha256((json.dumps(split, indent=2, sort_keys=True) + "\n").encode()).hexdigest()
    if split["records_sha256"] != RECORDS or digest != SPLIT_SHA:
        raise ValueError("Different Lenghu index or E4 calibration partition")
    identity = inspect_human_dataset(human, verify_splits={"train", "validation"})
    calibration = _role(human, "train", split["samples"]["calibration"])
    validation = _role(human, "validation")
    if (calibration[-1]["episodes"] != split["episodes"]["calibration"]
            or validation[-1]["images"] != 150 or len(validation[-1]["episodes"]) != 28):
        raise ValueError("Unexpected E4 sample population")
    return split, identity, calibration, validation


def _check_fit(run, history, path, split, identity, arm, *, fit_counts=FIT_COUNTS):
    n = len(split["samples"]["fit"])
    expected = 1 / np.sqrt(fit_counts)
    if (run["config"].get("reserve_calibration") is not True or run["calibration_split"] != split
            or run["dataset"] != identity or run["training_images"] != n
            or run["training_pixel_counts"] != fit_counts
            or not np.allclose(run["class_weights"], expected/expected.mean(), rtol=1e-12, atol=0)
            or run["human_sampling"] != {"mode": "uniform", "training_draws_per_epoch": n,
                                        "contamination_bearing_episodes": []}
            or any(row["teacher_selected_pixels"] or row["teacher_kl_batch_mean"] is not None
                   for row in history)):
        raise ValueError("Fit roster, weighting or sampling does not match E4")
    check_rates(run["optimizer"], history, arm, 1e-4, draws_per_epoch=n)
    with zipfile.ZipFile(path / "training_source_snapshot.zip") as archive:
        for name in ("ml/coc/calibration_split.py", "ml/coc/data.py", "ml/train/train_cloud_segmentation.py"):
            digest = hashlib.sha256(archive.read(name)).hexdigest()
            allowed = {sha256_file(Path(__file__).resolve().parents[2] / name)}
            # E5 added an opt-in augmentation stream. Retain exact replay
            # of the archived E4 trainer, which predates that argument.
            if name == "ml/train/train_cloud_segmentation.py" and "pair_tiny_augmentation" not in run["config"]:
                allowed.add(E4_TRAINER_SHA)
            if digest != run["source_sha256"][name] or digest not in allowed:
                raise ValueError(f"Training code differs from the verified E4 implementation: {name}")


@torch.inference_mode()
def _predict(model, role):
    data, valid, *_ = role
    loader = DataLoader(data, batch_size=16, shuffle=False, num_workers=0)
    result = []
    for i, batch in enumerate(loader):
        logits = model(batch["image"]).permute(0, 2, 3, 1).numpy()
        if not np.isfinite(logits).all():
            raise ValueError("Invalid checkpoint logits")
        result.append(logits[valid[16*i:16*i+len(logits)]])
    return np.concatenate(result)


def _reconcile(logits, truth, episode, info, raw, report):
    names = info["episodes"]
    codes = 9 * episode + 3 * truth + logits.argmax(axis=1)
    counts = np.bincount(codes, minlength=9 * len(names)).reshape(-1, 3, 3)
    if (set(report["by_episode"]) != set(names)
            or any(not np.array_equal(counts[i], report["by_episode"][name]["confusion_matrix"])
                   for i, name in enumerate(names))
            or not np.isclose(raw[2].mean(), report[NLL], atol=1e-6, rtol=0)):
        raise ValueError("Independent replay differs from the validation counts or NLL")
    return counts.sum(axis=0).tolist()


def evaluate_trial(path, arm, seed, prepared):
    split, identity, calibration, validation = prepared
    run, quality, history, receipt = _read_case(path, seed, False, "uniform", schedule=arm, weight_decay=1e-4)
    _check_fit(run, history, path, split, identity, arm)
    strata = _strata(*validation)
    _, _, truth, episode, info = validation
    results, stats = {}, {}
    for cp, key in CHECKPOINTS.items():
        model, _ = load_checkpoint(path / ("last.pt" if cp == "last" else "best.pt"))
        fit_logits = _predict(model, calibration)
        fit = fit_temperature(fit_logits, calibration[2])
        logits = _predict(model, validation)
        raw = score_pixels(logits, truth, 1.0)
        scaled = score_pixels(logits, truth, fit["temperature"])
        matrix = _reconcile(logits, truth, episode, info, raw, quality[key])
        stats[cp] = {}
        for label, mask in strata.items():
            stats[cp][label] = np.stack([
                episode_statistics(tuple(x[mask] for x in scores), episode[mask], len(info["episodes"]))
                for scores in (raw, scaled)])
        results[cp] = {
            "fit": fit, "confusion_matrix": matrix,
            "calibration_logits_sha256": hashlib.sha256(fit_logits.tobytes()).hexdigest(),
            "validation_logits_sha256": hashlib.sha256(logits.tobytes()).hexdigest(),
            "risk_coverage": {"before": risk_coverage(raw), "after": risk_coverage(scaled)},
            "strata": {label: {"before": reliability(pair[0].sum(axis=0)),
                               "after": reliability(pair[1].sum(axis=0))}
                       for label, pair in stats[cp].items()},
        }
    return {"artifact": receipt, **results}, stats


def summarize_pair(left, right, *, bootstrap=True):
    """Inputs have shape (seed, episode, statistic). Preserve seed pairing."""
    if left.shape != right.shape or left.ndim != 3:
        raise ValueError("Incompatible groups")
    before, after = (x.sum(axis=1) for x in (left, right))
    if (before[:, COUNT].sum(axis=1) == 0).any():
        return {"supported": False, "ece_not_increased": False}
    if not np.array_equal(before[:, COUNT].sum(axis=1), after[:, COUNT].sum(axis=1)):
        raise ValueError("Different score denominators")
    means = [{k: float(v.mean()) for k, v in endpoints(x).items()} for x in (before, after)]
    delta = {key: means[1][key] - value for key, value in means[0].items()}
    out = {"supported": True, "before": means[0], "after": means[1], "delta": delta,
           "ece_not_increased": delta["ece"] <= 0,
           "stacked_before": reliability(before.sum(axis=0)), "stacked_after": reliability(after.sum(axis=0)),
           "episodes_with_support": int(np.count_nonzero(left[0, :, COUNT].sum(axis=-1)))}
    if bootstrap:
        out["paired_delta_95pct"] = paired_change(left, right)
    return out


def summarize_arm(values, names):
    strata = {key: summarize_pair(*value) for key, value in values.items()}
    episodes = {name: summarize_pair(*(x[:, i:i+1] for x in values["all"]), bootstrap=False)
                for i, name in enumerate(names)}
    supported = {k: x["delta"]["ece"] for k, x in episodes.items() if x["supported"]}
    failures = [k for k, row in strata.items() if not row["ece_not_increased"]]
    return {"strata": strata, "by_episode": episodes,
            "worst_episode_delta_ece": max(supported, key=supported.get) if supported else None,
            "failed_strata": failures, "meets_ece_rule": not failures}


def evaluate(human, runs):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    prepared = prepare(human)
    split, identity, calibration, validation = prepared
    trials, groups = {}, {}
    reference = None
    for arm in ARMS:
        evidence = []
        for seed in SEEDS:
            trial = f"{arm}-{seed}"
            trials[trial], stats = evaluate_trial(runs / trial, arm, seed, prepared)
            source = trials[trial]["artifact"]["source_evidence"]
            signature = source["computation_sha256"], source["versions"]
            if reference is not None and signature != reference:
                raise ValueError("Training sources or versions differ across trials")
            reference = signature
            evidence.append(stats)
        groups[arm] = {cp: {label: np.stack([e[cp][label] for e in evidence], axis=1)
                            for label in evidence[0][cp]} for cp in CHECKPOINTS}

    summaries = {}
    for cp in CHECKPOINTS:
        result = {arm: summarize_arm(groups[arm][cp], validation[-1]["episodes"]) for arm in ARMS}
        result["cosine_minus_fixed"] = {
            label: summarize_pair(groups["fixed"][cp]["all"][i], groups["cosine"][cp]["all"][i])
            for i, label in enumerate(("raw", "scaled"))}
        summaries[cp] = result
    return {"design": "IBR-84 E4 v1", "primary": "last", "secondary": "selected",
            "selection_note": "Selected checkpoints reuse validation. Their results are descriptive only.",
            "bounds": BOUNDS, "bins": BINS, "class_order": CLASS_NAMES,
            "metric": "Mean per-seed top-label ECE. Stacked reliability counts sum pixel-seed observations.",
            "bootstrap": {"unit": "paired supported episode", "seed": 17, "draws": 10000},
            "records_sha256": identity["records_sha256"], "split_sha256": SPLIT_SHA, "split": split,
            "calibration": calibration[-1], "validation": validation[-1],
            "evaluation_source_sha256": {name: sha256_file(Path(__file__).with_name(name))
                                         for name in ("coc_e4.py", "coc_temperature.py")},
            "trials": trials, "comparisons": summaries, "final_test_used": False, "runtime_eligible": False,
            "local_target_domain_qualified": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--human-root", type=Path, required=True)
    parser.add_argument("runs", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.human_root, args.runs), allow_nan=False, indent=2))
