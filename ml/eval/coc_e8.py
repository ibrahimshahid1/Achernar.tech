"""Score fixed residual, weighting, history and obstruction controls out of episode.

The optional validation study uses the historical E4 checkpoints. It also fits
residuals on cross-fitted features and evaluates them on the same E4 validation
frames. That diagnostic is separate from the primary out-of-fold comparison.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from ml.coc import IGNORE_INDEX
from ml.coc.checkpoint import load_checkpoint
from ml.coc.data import HumanCloudDataset, asset, inspect_human_dataset
from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_e5, coc_native
from ml.eval.coc_history import MANIFEST_SHA
from ml.train import coc_folds as folds, coc_residual as residual, coc_temporal as e7


E7_REPORTS = {
    17: "0c76486c299504d01d51b4e6493be21fab5507f2132171478b714074154d7309",
    18: "0d58d07cc1a4e9fe0ffa0038f7e62e0cf705f0d797e354fb78474381f62ea87e",
    19: "14c6c6ce7f3424d7e245fbd6d6f10ca1b12b5530a131380bea401ce6e41088d1",
}
E7_CHECKS = {"original": "original", "weighted_current": "current",
             "weighted_temporal": "temporal", "reflected": "reflected"}
PLAN_SHA = "fb0156ec2664cef6414a882faf655c41efa2564d224592432ee90d1a55a0f224"


def sources():
    return {p.name: sha256_file(p) for p in map(Path, (
        __file__, folds.__file__, residual.__file__, e7.__file__, coc_native.__file__))}


def validate_assets(human):
    """Verify the 150 development targets only. Fold datasets verify their own assets.

    The publisher's original train split also contains the E4 calibration
    subset. Never request a blanket asset check of that split here.
    """
    inspect_human_dataset(human, verify_splits={"validation"})
    data = HumanCloudDataset(human, "validation", e7.SIZE)
    if (len(data) != 150 or len({r["split_group"] for r in data.records}) != 28
            or [sum(r["pixel_counts"][str(c)] for r in data.records) for c in range(3)]
            != coc_e5.NATIVE_PIXELS):
        raise ValueError("Validation population changed")
    return data


def fold_model(runs, split, seed):
    root = runs / "base" / f"{seed}-{split['fold']}"
    record = json.loads((root/"run.json").read_text())
    checkpoint = record.pop("checkpoint")
    if (record["split"] != split or record["seed"] != seed or record["runtime_eligible"]
            or record["final_test_used"] or record["source_sha256"] != sha256_file(Path(folds.__file__))
            or checkpoint != sha256_file(root/"last.pt") or len(record["history"]) != folds.EPOCHS):
        raise ValueError("Invalid development fold artifact")
    model, state = load_checkpoint(root/"last.pt")
    if (state["research_e8"] != folds.fingerprint(record) or state["variant"] != "tiny"
            or state["size"] != e7.SIZE):
        raise ValueError("Model and fold record disagree")
    return model, record["training_counts"], checkpoint


def cross_fitted_samples(human, source, history, runs, seed, chosen):
    """Fit the second stage with current/previous scores from unseen episodes."""
    bank, hashes = {}, []
    for fold in range(folds.FOLDS):
        split = folds.partition(human, fold)
        data = folds.dataset(human, split["evaluation"])
        model, _, sha = fold_model(runs, split, seed)
        hashes.append(sha)
        residual.collect(bank, chosen, e7.batches(data, model, source, history))
    return residual.assemble(bank, chosen), hashes


def native_truth(human, record):
    with Image.open(asset(human, record["mask"])) as f:
        mask = np.array(f)
    if mask.shape != (512, 512) or not np.isin(mask, [0, 1, 2, IGNORE_INDEX]).all():
        raise ValueError("Invalid native annotation")
    keep = mask != IGNORE_INDEX
    return torch.from_numpy(keep), mask[keep].astype(np.int64)


def classify(scores, truth, obstruction=None):
    if scores.shape != (len(truth), 3) or not torch.isfinite(scores).all():
        raise ValueError("Invalid labeled scores")
    free = scores.argmax(1).numpy()
    if obstruction is None:
        obstruction = free == 2
    routed = np.where(obstruction, 2, scores[:, :2].argmax(1).numpy())
    if not np.array_equal(routed == 2, obstruction):
        raise ValueError("Routed obstruction drift")

    def confusion(predicted):
        return np.bincount(3*truth + predicted, minlength=9).tolist()

    return confusion(free), confusion(routed), obstruction


@torch.no_grad()
def evaluate(data, human, model, source, history, heads, reference=None):
    frames = []
    for batch, x, age, _ in e7.batches(data, model, source, history):
        offset = len(frames)
        targets = []
        for i, name in enumerate(batch["sample_id"]):
            r = data.records[offset+i]
            if name != r["sample_id"] or r["split_group"] != batch["split_group"][i]:
                raise ValueError("Target order changed")
            keep, truth = native_truth(human, r)
            targets.append((keep, truth))
            frames.append(dict(name=name, group=r["split_group"], age=int(age[i]),
                               era=r["camera_era"], change=float(x[i, e7.CURRENT+7].mean()),
                               counts={}))
        fixed = [None] * len(targets)
        for arm, logits in residual.predict(x, age, heads):
            native = coc_native.project(logits, (512, 512), "bilinear")
            for i, (keep, truth) in enumerate(targets):
                row = frames[offset+i]
                scores = native[i].permute(1, 2, 0)[keep]
                free, routed, fixed[i] = classify(scores, truth, fixed[i])
                row["counts"][arm] = free
                if arm != "original":
                    row["counts"]["routed_"+arm] = routed
                if row["age"] == 0 and (free != routed or free != row["counts"]["original"]):
                    raise ValueError("Cold start altered original prediction")
                if reference is not None and arm in E7_CHECKS:
                    prior = reference["frames"][offset+i]
                    if (row["name"] != prior["name"] or row["age"] != prior["age"]
                            or free != prior["counts"][E7_CHECKS[arm]][:9]):
                        raise ValueError(f"Original E7 {arm} counts failed to reproduce")
            del native
    if len(frames) != len(data):
        raise ValueError("Incomplete evaluation")
    return frames


def trial(human, source, database, runs, seed, fold=None, controls=None, original=None):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    rows, plan = folds.roster(human)
    if folds.fingerprint(plan) != PLAN_SHA or seed not in folds.SEEDS:
        raise ValueError("Unexpected fold assignment or model seed")
    full = folds.dataset(human, [r["sample_id"] for r in rows])
    val = (validate_assets(human) if fold is None
           else HumanCloudDataset(human, "validation", e7.SIZE))
    history = e7.check_history(source, database, full, val, MANIFEST_SHA)
    reference = None
    if fold is not None:
        split = folds.partition(human, fold)
        model, counts, checkpoint = fold_model(runs, split, seed)
        train = folds.dataset(human, split["fit"])
        test = folds.dataset(human, split["evaluation"])
        target = runs / "cv" / f"{seed}-{fold}"
    else:
        if controls is None or original is None:
            raise ValueError("Validation requires E4 and E7 inputs")
        path = original / str(seed) / "trial.json"
        if sha256_file(path) != E7_REPORTS[seed]:
            raise ValueError("Unrecognized E7 receipt")
        reference = json.loads(path.read_text())
        base = controls / f"cosine-{seed}" / "last.pt"
        checkpoint = sha256_file(base)
        if checkpoint != reference["checkpoint"]:
            raise ValueError("Unrecognized E4 original")
        model, _ = load_checkpoint(base)
        counts = coc_e5.FIT_PIXELS[e7.SIZE]
        train, test = full, val
        target = runs / "validation" / str(seed)
    if counts != train.pixel_counts_by_image().sum(0).tolist():
        raise ValueError("Unexpected fold label support")
    target.mkdir(parents=True, exist_ok=False)
    chosen = residual.selection([r["sample_id"] for r in train.records])
    bank = {}
    residual.collect(bank, chosen, e7.batches(train, model, source, history))
    pixels, truth = residual.assemble(bank, chosen)
    del bank
    support = torch.bincount(truth).tolist()
    if reference and support != reference["fit_pixels"]:
        raise ValueError("Fitting draw differs from E7")
    heads, curves = {}, {}

    def fit_heads(prefix, values):
        for weighting in residual.WEIGHTS:
            for feature in residual.INPUTS:
                name = prefix+weighting+"_"+feature
                heads[name], curves[name] = residual.fit(values, truth, counts, seed, feature, weighting)
                print(seed, fold, name, curves[name][-1], flush=True)

    fit_heads("", pixels)
    del pixels
    extra = []
    if reference:
        (cross, labels), extra = cross_fitted_samples(human, source, history, runs, seed, chosen)
        if not torch.equal(labels, truth):
            raise ValueError("Cross-fitted and in-sample labels differ")
        fit_heads("cross_", cross)
        del cross
    frames = evaluate(test, human, model, source, history, heads, reference)
    model_file = target/"heads.pt"
    torch.save({k: head.state_dict() for k, head in heads.items()}, model_file)
    report = dict(seed=seed, fold=fold, plan=PLAN_SHA, manifest=MANIFEST_SHA,
                  base=checkpoint, cross_models=extra, source=sources(), heads=sha256_file(model_file),
                  fit_pixels=support, fit_counts=counts, fit_images=len(train), curves=curves,
                  frames=frames, runtime_eligible=False, final_test_used=False)
    with (target/"trial.json").open("x") as f:
        json.dump(report, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("human", "source", "database", "runs", "controls", "original"):
        cli.add_argument("--"+arg, type=Path, required=arg not in ("controls", "original"))
    cli.add_argument("--seed", type=int, choices=folds.SEEDS, required=True)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fold", type=int, choices=range(folds.FOLDS))
    mode.add_argument("--validation", action="store_true")
    options = vars(cli.parse_args())
    options.pop("validation")
    trial(**options)
