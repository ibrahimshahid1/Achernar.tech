"""Episode-held-out obstruction review using only current-frame RGB summaries.

The target is a whole-camera event (>30% obstructed). Incomplete annotations
often cannot settle this. Fit only on provable cases, plus separate extreme
assumptions as stress tests. Scores are *not* calibrated deployment risks.
Neither this experiment nor its labels change the RGB mask or cloud head.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_area_bounds as area, coc_risk as risk, coc_risk_inputs as inputs
from ml.train import coc_folds as folds, coc_nested as nested

FEATURES = ("blocked_soft", "blocked_p90", "blocked_fraction")
FITS = ("certain", "all_unknown_low", "all_unknown_high")
ARMS = ("hard", "fraction", "soft", *FITS)
BUDGET = 10


def as_features(camera):
    """No timestamp, history, episode, label coverage or draft information."""
    if camera is None or risk.predictors(camera) is None:
        return None
    raw = camera["features"]
    x = np.asarray([raw[k] for k in FEATURES], dtype=float)
    if (not np.isfinite(x).all() or np.any((x < 0) | (x > 1))
            or abs(x[-1] - camera["blocked"] / camera["support"]) > 1.e-7):
        raise ValueError("Invalid original RGB summaries")
    return x


def predict(x, model):
    z = (x - model["center"]) / model["scale"]
    logit = model["coef"][0] + z @ model["coef"][1:]
    return np.exp(-np.logaddexp(0., -logit))


def fit(x, truth):
    """Uniform per-image penalty as in IBR-99. Unknowns never train the primary model."""
    y = np.asarray(truth)
    if x.ndim != 2 or x.shape != (len(y), len(FEATURES)) or not set(y) <= {"high", "low", "ambiguous"}:
        raise ValueError("Invalid training table")
    fits = {}
    cuts = {"fraction": risk.threshold(x[:, 2], BUDGET), "soft": risk.threshold(x[:, 0], BUDGET)}
    for name in FITS:
        keep = y != "ambiguous" if name == "certain" else np.ones(len(y), dtype=bool)
        targets = y != "low" if name == "all_unknown_high" else y == "high"
        model = risk.logistic(x[keep], targets[keep])
        fits[name] = model
        # The operating point uses the distribution of all eligible training
        # exposures including ambiguous observations, without their labels.
        cuts[name] = risk.threshold(predict(x, model), BUDGET)
    return dict(features=list(FEATURES), fits=fits, cuts=cuts, train=dict(Counter(truth)))


def scores(x, spec):
    if spec["features"] != list(FEATURES):
        raise ValueError("Incompatible feature order")
    return {"fraction": float(x[2]), "soft": float(x[0]),
            **{k: float(predict(x, m)) for k, m in spec["fits"].items()}}


def evaluate(train, test, seed, outer):
    if (not train or not test or {r["group"] for r in train} & {r["group"] for r in test}
            or len({r["name"] for r in train+test}) != len(train)+len(test)):
        raise ValueError("Overlap or incomplete partition")
    eligible = [(r["x"], r["gate"]) for r in train if r["x"] is not None]
    spec = fit(np.stack([a for a, _ in eligible]), [gate for _, gate in eligible])
    results = []
    for row in test:
        x = row["x"]
        values = None if x is None else scores(x, spec)
        flagged = [] if x is not None else list(ARMS)
        if values is not None:
            flagged.extend(k for k, v in values.items() if v > spec["cuts"][k])
        results.append(dict(seed=seed, fold=outer, name=row["name"], group=row["group"],
                            gate=row["gate"], scores=values, flagged=flagged, matched=[]))
    # Sort *only* for a retrospective equal-count comparison. Never used at inference.
    subset = [r for r in results if r["scores"] is not None]
    n = sum("certain" in r["flagged"] for r in subset)
    for k in ARMS[1:]:
        ix = risk.ordered([r["scores"][k] for r in subset], [r["name"] for r in subset])
        for j in ix[:n]:
            subset[j]["matched"].append(k)
    return results, spec


def summary(rows, key="flagged", arms=ARMS):
    result = {}
    for mode in arms:
        def flag(r):
            return mode in r[key] or r["scores"] is None
        by_gate = {}
        for gate in ("high", "low", "ambiguous", "missing"):
            selected = [r for r in rows if r["gate"] == gate]
            count = Counter(r["name"] for r in selected if flag(r))
            by_gate[gate] = dict(n=len(selected), flagged=sum(count.values()), images_any=len(count),
                                 images_all=sum(t == len(folds.SEEDS) for t in count.values()))
        result[mode] = dict(reports=sum(not flag(r) for r in rows), groups=by_gate)
    return result


def evidence(rows, method="certain", baseline="fraction"):
    """Paired episode resampling of the change in high and low flag rates."""
    names = sorted({r["group"] for r in rows})
    lookup = {g: i for i, g in enumerate(names)}
    results = {}
    for group in ("high", "low", "ambiguous"):
        numer = np.zeros(len(names))
        denom = np.zeros(len(names))
        for r in rows:
            if r["gate"] != group:
                continue
            i = lookup[r["group"]]
            numer[i] += (method in r["matched"]) - (baseline in r["matched"])
            denom[i] += 1
        if not denom.any():
            continue
        index = np.random.default_rng(104).integers(len(names), size=(10000, len(names)))
        total = denom[index].sum(1)
        positive = total > 0
        draws = 100 * numer[index].sum(1)[positive] / total[positive]
        keep = denom < denom.sum()
        omitted = 100 * (numer.sum()-numer[keep]) / (denom.sum()-denom[keep])
        results[group] = dict(episodes=int((denom > 0).sum()), difference_pp=100*numer.sum()/denom.sum(),
                              interval_pp=np.quantile(draws, [.025, .975]).tolist(), draws=len(draws),
                              leave_one_episode_pp=[float(min(omitted)), float(max(omitted))] if len(omitted) else None)
    return results


def reliability(rows):
    """Descriptive only. Conditioning on provability biases these scores."""
    chosen = [r for r in rows if r["gate"] in ("high", "low") and r["scores"] is not None]
    y = np.asarray([r["gate"] == "high" for r in chosen], float)
    result = {}
    for method in FITS:
        x = np.asarray([r["scores"][method] for r in chosen])
        bins = []
        for i in range(5):
            mask = (np.minimum(4, (5*x).astype(int)) == i)
            if mask.any():
                bins.append(dict(bin=i, cases=int(mask.sum()), score=float(x[mask].mean()),
                                 rate=float(y[mask].mean())))
        result[method] = dict(bins=bins, brier=float(np.mean((x-y)**2)),
                              mean=float(x.mean()), observed=float(y.mean()))
    return result


def load_area(runs, seed):
    path = runs / f"area-{seed}.json"
    ref = json.loads(path.read_bytes())
    expected = sha256_file(inputs.single_run(runs, seed, None))
    if (ref["source"] != sha256_file(Path(area.__file__)) or ref["seed"] != seed
            or ref["runtime_eligible"] is not False or ref["final_test_used"] is not False
            or ref["original"] != expected):
        raise ValueError("Mismatched area evidence")
    mapping = {}
    for r in ref["frames"]["cv"]:
        a = r["area"]
        if a is not None and a["gate"] != area.bounds(a["counts"], a["support"])["gate"]:
            raise ValueError("Invalid proof status")
        if r["name"] in mapping:
            raise ValueError("Duplicated camera count")
        mapping[r["name"]] = r
    return mapping, sha256_file(path)


def crossfits(human, source, database, runs):
    roster, plan, history = nested.context(human, source, database)
    assignments, masks = inputs.geometry(database, history)
    mask_hash = folds.fingerprint(assignments)
    blocks, hashes = [], {}
    previous = None
    for seed in folds.SEEDS:
        bounds, hashes[f"area-{seed}.json"] = load_area(runs, seed)
        if bounds.keys() != {r["sample_id"] for r in roster}:
            raise ValueError("Wrong calibration roster")
        common = {k: None if r["area"] is None else r["area"]["counts"] for k, r in bounds.items()}
        if previous is not None and previous != common:
            raise ValueError("Producer counts differ by seed")
        previous = common
        groups = {}
        for pair in [None, *range(len(nested.PAIRS))]:
            batches, digest = risk.check_input(human, runs, seed, pair, plan, roster, history, mask_hash)
            hashes[inputs.single_run(runs, seed, pair).name] = digest
            for fold, part in batches.items():
                if fold is None:
                    continue
                batch = []
                for r in part:
                    name = r["name"]
                    key = assignments[name]
                    a = bounds[name]["area"]
                    if (bounds[name]["group"] != r["group"] or key != r["mask"]
                            or (key is None) != (a is None)
                            or (a and (a["support"] != 16*r["camera"]["support"]
                                       or a["support"] != 16*int(masks[key].sum())))):
                        raise ValueError("Changed active camera geometry")
                    batch.append(dict(name=name, group=r["group"], x=as_features(r["camera"]),
                                      gate=a["gate"] if a else "missing"))
                groups[pair, fold] = batch
        for outer in range(folds.FOLDS):
            training = []
            for inner in range(folds.FOLDS):
                if inner != outer:
                    pair = nested.PAIRS.index(tuple(sorted((outer, inner))))
                    training.extend(groups[pair, inner])
            test = groups[None, outer]
            if len(training)+len(test) != len(roster):
                raise ValueError("Incorrect nested partition")
            blocks.append((training, test, seed, outer))
    return blocks, hashes


def collect(human, source, database, runs):
    blocks, hashes = crossfits(human, source, database, runs)
    rows, fits = [], []
    for training, test, seed, outer in blocks:
        fold_rows, fit_spec = evaluate(training, test, seed, outer)
        rows.extend(fold_rows)
        fits.append(dict(seed=seed, fold=outer, **fit_spec))
    return dict(dev_only=True, runtime_eligible=False, final_test_used=False,
                code=sha256_file(Path(__file__)), inputs=hashes, budget=BUDGET, fits=fits,
                prospective=summary(rows), matched_descriptive=summary(rows, "matched"),
                certain_minus_fraction_matched=evidence(rows), conditional=reliability(rows), rows=rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("human", "source", "database", "runs", "out"):
        cli.add_argument("--"+arg, type=Path, required=True)
    args = cli.parse_args()
    result = collect(args.human, args.source, args.database, args.runs)
    with args.out.open("x") as handle:
        json.dump(result, handle, allow_nan=False, separators=(",", ":"))
        handle.write("\n")


if __name__ == "__main__":
    main()
