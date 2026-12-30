"""Hold history, masks and report guards fixed while recalibrating single-frame scores."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
import torch

from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval import coc_cold_start as cold, coc_e8 as e8, coc_noage_joint as joint
from ml.eval import coc_noage_score as score, coc_replay, coc_risk_inputs as inputs
from ml.eval import coc_sky_report as sky, coc_transfer_correction as transfer
from ml.train import coc_calibration_bank as bank, coc_folds as folds
from ml.train import coc_margin_calibration as calibration, coc_noage as noage

COMBINED = "e2ec2bf7638a340a39a5d83be4efc3bc1be2893b7db87296eba76e91b5b78a2e"
ARMS = ("original", "weighted_current", "bounded", *calibration.METHODS)
BINS = 10


def reliability(z, y):
    """Sufficient statistics on matched visible labels. No imputation outside them."""
    if z.ndim != 1 or z.shape != y.shape or not np.isfinite(z).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected finite annotated sky scores")
    p = expit(z)
    idx = np.minimum((BINS*p).astype(int), BINS-1)
    confident = abs(z) >= sky.MARGIN
    wrong = (z > 0) != y
    return dict(
        pixels=len(z), cloudy=int(y.sum()), incorrect=int(wrong.sum()),
        confident=int(confident.sum()), confident_errors=int((confident & wrong).sum()),
        nll=float(np.logaddexp(0., np.where(y, -z, z)).sum()), brier=float(np.square(p-y).sum()),
        bins=[np.bincount(idx, weights=v, minlength=BINS).tolist() for v in (None, p, y)],
    )


def calibrated_views(logits, current, head, spec):
    """Keep cloud ranking under slope-only calibration and RGB obstruction for all arms."""
    bounded = joint.adjusted_scores(logits, head)
    views = dict(original=logits, weighted_current=current, bounded=bounded)
    for method in calibration.METHODS:
        params = spec[method]
        if method == "temperature" and params["intercept"] != 0:
            raise ValueError("Temperature changed the zero crossing")
        transformed = bounded.clone()
        transformed[1] = calibration.apply(bounded[1].double(), params)
        views[method] = transformed
    if not torch.equal(views["temperature"][1] > 0, bounded[1] > 0):
        raise ValueError("Temperature changed a hard prediction")
    return views


def evaluate(logits, current, head, spec, truth, previous, mask, ref, control, paired, checked):
    views = calibrated_views(logits, current, head, spec)
    visible = logits.argmax(0) != 2
    valid = visible & (truth < 2)
    if int(valid.sum()) != checked["matched"] or int(visible.sum()) != checked["visible"]:
        raise ValueError("Changed scoring support")
    result = {}
    for method, single in views.items():
        gap = single[1] - single[0]
        total = int(((gap > 0) & visible).sum())
        if method in transfer.ARMS and total != checked["methods"][method]["cloud"]:
            raise ValueError("Changed reference cloud decisions")
        measured = joint.measure(logits, single, previous, mask, ref)
        if method == "bounded" and any(measured[k] != control[k] for k in measured):
            raise ValueError("Bounded policy did not reproduce")
        if method == "weighted_current":
            target = paired if previous is not None else ref["camera"]
            if measured["joint"] != target:
                raise ValueError("Old correction did not reproduce")
        result[method] = dict(
            stats=reliability(gap[valid].double().numpy(), truth[valid].numpy()),
            single=measured["bounded"], routed=measured["joint"])
    if previous is not None and result["temperature"]["routed"] != result["bounded"]["routed"]:
        raise ValueError("Rescaling the fallback changed a paired decision")
    return result


def fit_spec(fits, seed, study, fit, banks):
    path = fits / str(seed) / "calibration.json"
    meta = json.loads(path.read_bytes())
    if (meta["seed"] != seed or meta["plan"] != e8.PLAN_SHA or meta["split"] != folds.SPLIT_SHA
            or meta["source"] != sha256_file(calibration.__file__)
            or meta["bank_source"] != sha256_file(bank.__file__)
            or meta["transfer"] != bank.DEVELOPMENT[seed] or not meta["development_only"]
            or any(meta[k] != v for k, v in transfer.FLAGS.items())
            or [r["fold"] for r in meta["folds"]] != list(range(folds.FOLDS))):
        raise ValueError("Unrecognized calibration")
    rows, plan = folds.roster(fit)
    training = [(row, plan[row["split_group"]]) for row in rows]
    args = banks / str(seed), seed, training, study
    for i, spec in enumerate(meta["folds"]):
        if spec != dict(fold=i, **calibration.calibrate(*args, i)):
            raise ValueError("Refitted calibration changed")
    return meta, sha256_file(path)


@torch.inference_mode()
def run(fit, legacy, database, registered, prior, banks, fits, seed, out):
    if out.exists():
        raise FileExistsError(out)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    reference = score.read(registered, cold.REPLAY_SHA)
    old = score.read(prior / "reviewed/combined.json", COMBINED)
    study = bank.baseline(prior, seed)
    params, receipt = fit_spec(fits, seed, study, fit, banks)
    source = legacy / "ibr94-source"
    history = score.read(source / "manifest.json", e8.MANIFEST_SHA)
    roster, _ = folds.roster(fit)
    eras = {r["sample_id"]: r["camera_era"] for r in roster}
    rows = []
    for fold in range(folds.FOLDS):
        label = f"{seed}-{fold}.json"
        saved = score.read(prior / "recheck/joint" / label, old["joint_predictions"][label])
        verified = score.read(prior / "verified" / label, old["predictions"][label])
        trained = prior / "temporal" / str(seed) / str(fold)
        if not saved["noage"] == verified["model_receipt"] == sha256_file(trained / "receipt.json"):
            raise ValueError("Temporal checkpoint changed")
        controls = {r["name"]: r for r in saved["rows"]}
        paired = {r["name"]: r["views"]["noage"] for r in verified["rows"]}
        refs = {r["name"]: r for r in reference["frames"] if r["seed"] == seed and r["fold"] == fold}
        split = folds.partition(fit, fold)
        names = split["evaluation"]
        if set(names) != refs.keys() or set(names) != controls.keys():
            raise ValueError("Changed evaluation set")
        data = folds.dataset(fit, names)
        rgb, _, base = e8.fold_model(legacy / "ibr99", split, seed)
        head, checks = joint.correction_for(prior / "recheck/transfer" / str(seed), seed, fold, split, base)
        model = noage.load(trained, seed, fold)
        timed = joint.paired_predictions(fit, names, refs, source, history, rgb, model)
        if timed.keys() != paired.keys():
            raise ValueError("Changed history availability")
        _, heads = coc_replay.load_controls(legacy / "ibr99/cv" / f"{seed}-{fold}",
                                            seed, fold, base, ["weighted_current"])
        assignments, masks = inputs.geometry(database, {name: history[name] for name in names})
        for batch, original in transfer.batches(rgb, data):
            current = sky.current_only(heads["weighted_current"], batch["image"], original)
            if current is None:
                raise ValueError("Missing frozen fallback")
            for i, name in enumerate(batch["sample_id"]):
                mask = masks.get(assignments[name])
                arms = evaluate(original[i], current[i], head, params["folds"][fold], batch["mask"][i],
                                timed.get(name), mask, refs[name], controls[name], paired.get(name), checks[name])
                image = batch["image"][i]
                luma = (image * image.new_tensor([.299, .587, .114])[:, None, None]).sum(0)
                rows.append(dict(name=name, fold=fold, group=refs[name]["group"], era=eras[name],
                                 brightness=float(luma[mask].mean()) if mask is not None else None, arms=arms))
        print(seed, fold, "verified", len(rows), flush=True)
    if len(rows) != len(roster) or {r["name"] for r in rows} != eras.keys():
        raise ValueError("Incomplete replay")
    write_json(out, dict(seed=seed, reference=COMBINED, calibration=receipt,
                         code=sha256_file(__file__), rows=rows, **transfer.FLAGS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("fit", "legacy", "database", "registered", "prior", "banks", "fits", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=folds.SEEDS, required=True)
    run(**vars(parser.parse_args()))
