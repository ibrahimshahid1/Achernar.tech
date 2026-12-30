"""Fit strictly increasing recalibrations of the bounded cloud/clear log odds."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval import coc_e8 as e8, coc_transfer_correction as transfer
from ml.train import coc_calibration_bank as bank, coc_folds as folds

METHODS = ("temperature", "affine")


def apply(scores, parameters):
    slope, intercept = parameters["slope"], parameters["intercept"]
    if not np.isfinite([slope, intercept]).all() or slope <= 0:
        raise ValueError("Calibration must preserve ranking")
    return scores * slope + intercept


def weights(groups, sizes):
    """Weight each nonempty episode equally, then each of its eligible images."""
    eligible = Counter(g for g, n in zip(groups, sizes, strict=True) if n)
    if not eligible or any(n < 0 for n in sizes):
        raise ValueError("Invalid calibration support")
    return np.repeat([1 / (len(eligible) * eligible[g] * n) if n else 0
                      for g, n in zip(groups, sizes, strict=True)], sizes)


def optimize(scores, truth, w, *, affine):
    """Binary log loss. Fail on degenerate or boundary solutions rather than extrapolate."""
    if (scores.ndim != 1 or scores.shape != truth.shape or w.shape != scores.shape
            or not np.isfinite(scores).all() or np.unique(truth).tolist() != [0, 1]
            or not np.isfinite(w).all() or (w <= 0).any() or not np.isclose(w.sum(), 1)):
        raise ValueError("Expected finite weighted scores and both sky classes")

    # A separable sample has no finite optimum. A tiny gradient on the
    # asymptote can still look like successful numerical convergence.
    clear, cloud = scores[truth == 0], scores[truth == 1]
    if affine:
        separated = clear.max() <= cloud.min() or cloud.max() <= clear.min()
    else:
        separated = (clear.max() <= 0 <= cloud.min() or cloud.max() <= 0 <= clear.min())
    if separated:
        raise ValueError("Calibration needs overlapping classes")

    def objective(theta):
        z = scores * theta[0] + (theta[1] if affine else 0.)
        loss = w @ np.logaddexp(0., np.where(truth, -z, z))
        residual = w * (expit(z) - truth)
        grad = [scores @ residual]
        if affine:
            grad.append(residual.sum())
        return float(loss), np.asarray(grad)

    initial = [1., 0.] if affine else [1.]
    bounds = [(1e-6, 100.)] + ([(-20., 20.)] if affine else [])
    fit = minimize(objective, initial, jac=True, method="L-BFGS-B", bounds=bounds,
                   options={"ftol": 1e-13, "gtol": 1e-9, "maxls": 80})
    if (not fit.success or not np.isfinite(fit.fun) or fit.fun > objective(initial)[0]+1e-10
            or not np.all(np.abs(objective(fit.x)[1]) <= 1e-6)
            or any(not low < value < high for value, (low, high) in zip(fit.x, bounds, strict=True))):
        raise ValueError("Unidentified or unconverged calibration")
    return dict(slope=float(fit.x[0]), intercept=float(fit.x[1]) if affine else 0.,
                log_loss=float(fit.fun), log_loss_before=objective(initial)[0], iterations=int(fit.nit))


def read_samples(root, seed, training, study, outer=None):
    """Verify full episode exclusion and score custody before loading any labels."""
    spec = {r["sample_id"]: (r["split_group"], plan) for r, plan in training}
    expected = {name for name, (_, f) in spec.items() if f != outer}
    paths = ["external"] if outer is None else [f"{outer}-{i}" for i in range(folds.FOLDS) if i != outer]
    seen, inputs = set(), {}
    groups, sizes, scores, truth = [], [], [], []
    for stem in paths:
        meta_path = root / (stem + ".json")
        meta = json.loads(meta_path.read_bytes())
        inputs[stem] = sha256_file(meta_path)
        if (meta["source"] != sha256_file(bank.__file__) or meta["seed"] != seed
                or meta["transfer"] != bank.DEVELOPMENT[seed] or meta["split"] != folds.SPLIT_SHA
                or meta["plan"] != e8.PLAN_SHA or any(meta[k] != v for k, v in transfer.FLAGS.items())):
            raise ValueError("Unexpected calibration data source")
        if outer is None:
            if meta["role"] != "external":
                raise ValueError("Only out-of-fold scores for the external fit")
        else:
            source = int(stem.split("-")[1])
            donor = next(r for r in study["folds"][outer]["training_models"] if r["fold"] == source)
            if (meta["role"] != "inner" or meta["donor"] != source or meta["fold"] != outer
                    or set(donor["omitted"]) != {source, outer} or meta["model"] != donor["checkpoint"]):
                raise ValueError("Wrong inner or outer fold")
        path = root / (stem + ".npz")
        info = meta["bank"]
        if sha256_file(path) != info["sha256"]:
            raise ValueError("Calibration scores changed")
        with np.load(path, allow_pickle=False) as data:
            names, ids = data["names"].tolist(), data["groups"].tolist()
            offsets, z, y = data["offsets"], data["scores"], data["labels"]
        if (info["order"] != folds.fingerprint(names) or info["images"] != len(names)
                or info["sampled"] != len(z) or offsets.shape != (len(names)+1,)
                or offsets[0] != 0 or offsets[-1] != len(z) or len(y) != len(z)
                or np.any(np.diff(offsets) < 0) or len(names) != len(set(names)) or seen.intersection(names)):
            raise ValueError("Inconsistent calibration rows")
        for name, group in zip(names, ids, strict=True):
            actual, fold = spec[name]
            if group != actual or fold == outer or (outer is not None and fold != source):
                raise ValueError("Calibration episode leaked")
        if outer is not None:
            if meta["halves"] != bank.half_assignment([(name, (g, None, None))
                                                        for name, g in zip(names, ids, strict=True)]):
                raise ValueError("Correction training half changed")
        seen.update(names)
        groups.extend(ids)
        sizes.extend(np.diff(offsets).tolist())
        scores.append(z)
        truth.append(y)
    if seen != expected:
        raise ValueError("Incomplete calibration support")
    return np.concatenate(scores), np.concatenate(truth), groups, sizes, inputs


def calibrate(*args):
    x, y, groups, sizes, inputs = read_samples(*args)
    w = weights(groups, sizes)
    return dict(images=len(groups), eligible=sum(n > 0 for n in sizes),
                episodes=len({g for g, n in zip(groups, sizes, strict=True) if n}),
                pixels=len(y), cloudy=int(y.sum()), banks=inputs,
                **{key: optimize(x, y, w, affine=key == "affine") for key in METHODS})


def run(fit, prior, banks, seed, out, external_only=False):
    if out.exists():
        raise FileExistsError(out)
    study = bank.baseline(prior, seed)
    rows, plan = folds.roster(fit)
    if folds.fingerprint(plan) != e8.PLAN_SHA:
        raise ValueError("Changed outer folds")
    training = [(row, plan[row["split_group"]]) for row in rows]
    args = banks / str(seed), seed, training, study
    external = calibrate(*args)
    if external["pixels"] != sum(study["training_for_external"][c] for c in ("clear", "cloudy")):
        raise ValueError("Changed full development support")
    fits = [] if external_only else [
        dict(fold=i, **calibrate(*args, i)) for i in range(folds.FOLDS)]
    write_json(out, dict(seed=seed, plan=e8.PLAN_SHA, split=folds.SPLIT_SHA,
                         source=sha256_file(__file__), bank_source=sha256_file(bank.__file__),
                         transfer=bank.DEVELOPMENT[seed], external=external, folds=fits,
                         development_only=True, **transfer.FLAGS))
    print("fit", seed, len(fits), {k: external[k]["slope"] for k in METHODS}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("fit", "prior", "banks", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=folds.SEEDS, required=True)
    parser.add_argument("--external-only", action="store_true")
    run(**vars(parser.parse_args()))
