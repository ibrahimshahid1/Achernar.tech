"""Paired, frozen E7 benchmark for past-only cloud and contamination detection."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from ml.coc.checkpoint import load_checkpoint
from ml.coc.data import HumanCloudDataset
from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_e5 as e5, coc_native as native
from ml.eval.coc_episode_audit import DATES
from ml.eval.coc_episode_replay import RECEIPTS
from ml.eval.coc_visibility import mean_seed_iou_change
from ml.train import coc_temporal as detector

ARMS = ("original", "current", "temporal", "reflected", "average")


def describe(x):
    report = native.describe(x)
    matrix = np.asarray(report["confusion"])
    true, pred = matrix[1].sum(), matrix[:, 1].sum()
    hit = matrix[1, 1]
    union = true + pred - hit
    report["metrics"].update(cloud_iou=float(hit/union) if union else None,
                             cloud_precision=float(hit/pred) if pred else None)
    return report


@torch.no_grad()
def replay(data, model, source, history, heads, inputs, expected):
    totals = {group: np.zeros(native.FIELDS) for group in inputs.episodes}
    frames = []
    for batch, x, age, wrong in detector.batches(data, model, source, history, mirrored=True):
        scores = detector.predict(x, age, wrong, *heads)
        offset = len(frames)
        for i, name in enumerate(batch["sample_id"]):
            target, group, mask, inside = inputs.targets[offset+i]
            if name != target or group != batch["split_group"][i]:
                raise ValueError("E7 target order mismatch")
            frames.append(dict(name=name, group=group, age=int(age[i]), counts={}))
        for arm in ARMS:
            z = native.project(scores[arm], (512, 512), "bilinear")
            for i, logits in enumerate(z):
                row = frames[offset+i]
                _, group, mask, inside = inputs.targets[offset+i]
                counts = native.image_counts(logits, mask, inside)
                row["counts"][arm] = counts.tolist()
                if arm == "original":
                    totals[group] += counts
                elif row["age"] == 0 and row["counts"][arm] != row["counts"]["original"]:
                    raise ValueError("Non-identity fallback")
            del z
    if (len(frames) != len(data) or list(totals) != list(expected["episodes"])
            or not np.allclose(list(totals.values()), expected["scores"]["last"], atol=1e-6, rtol=0)):
        raise ValueError("E7 single-frame baseline did not reproduce E5")
    return frames


def trial(human, database, source, controls, assessment, out, seed, manifest_sha256):
    if seed not in e5.SEEDS or sha256_file(assessment) != RECEIPTS["assessment"]:
        raise ValueError("Expected a frozen E5 trial")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    inputs = e5.Inputs.load(human)
    fit = HumanCloudDataset(human, "train", detector.SIZE, training_ids=inputs.split["samples"]["fit"])
    val = HumanCloudDataset(human, "validation", detector.SIZE)
    if len(fit) != 645 or fit.pixel_counts_by_image().sum(0).tolist() != e5.FIT_PIXELS[128]:
        raise ValueError("Fitting support changed")
    history = detector.check_history(source, database, fit, val, manifest_sha256)
    control = controls / f"cosine-{seed}"
    _, receipt = e5.verify(inputs, control, "cosine", seed)
    reference = json.loads(assessment.read_text())["trials"][control.name]
    digest = receipt["checkpoints"]["last"]["sha256"]
    if digest != reference["artifact"]["checkpoints"]["last"]["sha256"]:
        raise ValueError("Wrong checkpoint")
    out.mkdir(parents=True, exist_ok=False)
    model, _ = load_checkpoint(control / "last.pt")
    pixels, truth = detector.training_samples(fit, model, source, history)
    support = torch.bincount(truth, minlength=3).tolist()
    print("Training support", support, flush=True)
    heads, losses = [], {}
    for arm in ("current", "temporal"):
        head, loss = detector.fit_head(pixels, truth, seed, temporal=arm == "temporal")
        print(arm, "final objective", loss[-1], flush=True)
        heads.append(head)
        losses[arm] = loss
    del pixels, truth
    frames = replay(val, model, source, history, heads, inputs, reference)
    file = out / "heads.pt"
    torch.save(dict(research_e7={name: head.state_dict() for name, head in
                                zip(("current", "temporal"), heads, strict=True)},
                    manifest=manifest_sha256, base=digest, seed=seed), file)
    result = dict(seed=seed, fit_pixels=support, fit_images=len(fit),
                  fit_paired=sum(history[r["sample_id"]] is not None for r in fit.records),
                  manifest=manifest_sha256, checkpoint=digest, split=e5.SPLIT_SHA,
                  heads=sha256_file(file), frames=frames, losses=losses, torch=str(torch.__version__),
                  train_sha256=sha256_file(Path(detector.__file__)), eval_sha256=sha256_file(Path(__file__)),
                  runtime_eligible=False, final_test_used=False)
    (out / "trial.json").write_text(json.dumps(result, allow_nan=False, indent=2)+"\n")


def paired_counts(reports, select):
    all_counts = []
    keys = None
    for report in reports:
        groups = defaultdict(lambda: np.zeros((len(ARMS), native.FIELDS)))
        selected = []
        for frame in report["frames"]:
            if select(frame):
                selected.append((frame["name"], frame["group"], frame["age"]))
                groups[frame["group"]] += np.asarray([frame["counts"][k] for k in ARMS])
        if keys is None:
            keys = selected
        if keys != selected or len(set(keys)) != len(keys):
            raise ValueError("Targets or histories differ across seeds")
        if not groups:
            raise ValueError("Empty temporal subgroup")
        all_counts.append(np.stack(list(groups.values())))
    return np.stack(all_counts), keys


def summarize(reports, select):
    counts, keys = paired_counts(reports, select)
    results = {}
    for i, arm in enumerate(ARMS):
        a = counts[:, :, i]
        results[arm] = {"pooled": describe(a.sum((0, 1))), "by_seed": [describe(v.sum(0)) for v in a]}
    diffs = {}
    for control in ("original", "current", "reflected", "average"):
        a, b = counts[:, :, ARMS.index(control)], counts[:, :, ARMS.index("temporal")]
        comparison = native.compare(a, b)
        comparison["mean_seed_bootstrap"] = mean_seed_iou_change(a, b)
        diffs[control] = comparison
    passed = all(diffs[k]["consistent_iou_gain"] and diffs[k]["delta"]["cloud_recall"] >= 0
                 for k in ("original", "current"))
    return dict(images=len(keys), pairs=sum(age > 0 for _, _, age in keys), dates=counts.shape[1],
                arms=results, temporal_minus=diffs, passes_primary_checks=passed)


def assess(root):
    trials = []
    for seed in e5.SEEDS:
        out = root / str(seed)
        r = json.loads((out / "trial.json").read_text())
        if (r["seed"] != seed or r["split"] != e5.SPLIT_SHA or r["runtime_eligible"] or r["final_test_used"]
                or r["train_sha256"] != sha256_file(Path(detector.__file__))
                or r["eval_sha256"] != sha256_file(Path(__file__))
                or r["heads"] != sha256_file(out / "heads.pt") or len(r["frames"]) != 150
                or any(len(curve) != detector.EPOCHS for curve in r["losses"].values())):
            raise ValueError("Trial identity or artifact mismatch")
        trials.append(r)
    for k in ("fit_pixels", "fit_images", "fit_paired", "manifest"):
        if any(r[k] != trials[0][k] for r in trials):
            raise ValueError("Inconsistent fitting support")
    subsets = dict(validation=lambda f: True, eligible=lambda f: f["age"] > 0,
                   four=lambda f: f["name"][:10] in DATES, others=lambda f: f["name"][:10] not in DATES)
    report = {k: summarize(trials, v) for k, v in subsets.items()}
    report["manifest"] = trials[0]["manifest"]
    report["seeds"] = list(e5.SEEDS)
    report["fit_paired"] = trials[0]["fit_paired"]
    report["fit_pixels"] = trials[0]["fit_pixels"]
    report["final_test_used"] = report["runtime_eligible"] = False
    with (root / "assessment.json").open("x") as f:
        json.dump(report, f, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="mode", required=True)
    run = sub.add_parser("trial")
    for name in ("human", "database", "source", "controls", "assessment", "out"):
        run.add_argument("--"+name, required=True, type=Path)
    run.add_argument("--seed", required=True, type=int, choices=e5.SEEDS)
    run.add_argument("--manifest-sha256", required=True)
    sub.add_parser("assess").add_argument("root", type=Path)
    args = vars(cli.parse_args())
    (trial if args.pop("mode") == "trial" else assess)(**args)
