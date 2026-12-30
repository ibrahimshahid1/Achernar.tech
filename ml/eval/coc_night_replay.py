"""Replay paired cloud outcomes using the frozen public development calls only.

All differences in this module are single frame minus history. Keep numerical
quality separate from the two report policies, including counterfactual vetoes.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import median

import numpy as np

from ml.eval.coc_campaign import load_json, require, save
from ml.eval.coc_cold_quorum import PRIMARY
from ml.eval.coc_cold_start import REPLAY_SHA
from ml.eval.coc_decisive import REPLAY
from ml.eval.coc_reporting_bounds import outcomes
from ml.eval.coc_swarm import FLAGS, checked

DRAWS = 10000


def error_change(counts, support, single, history):
    """Sharp paired MAE change in pp on a potentially visible sky.

    On one common truth the difference of two absolute errors is monotone.
    Both endpoints are attainable by filling the gaps with clear or cloud.
    When all labelled pixels are blocked, the result is conditional on
    some sky actually being visible. Never count zero visibility as zero MAE.
    """
    clear, cloud, blocked = counts
    visible = support - blocked
    require(
        0 <= min(counts) and sum(counts) <= support and 0 <= single <= 1 and 0 <= history <= 1,
        "Invalid footprint or prediction",
    )
    if not visible:
        return None
    return sorted(
        100 * float(abs(single - v) - abs(history - v))
        for v in (Fraction(cloud, visible), 1 - Fraction(clear, visible))
    )


def paired_bootstrap(groups, values, *, draws=DRAWS, seed=121):
    """Each vector holds both endpoints of each metric for the same frame."""
    x = np.asarray(values, dtype=float)
    names, idx, counts = np.unique(groups, return_inverse=True, return_counts=True)
    require(
        x.ndim == 2 and len(x) == len(groups) and len(names) > 1 and np.isfinite(x).all(),
        "Expected finite rows from multiple groups",
    )
    totals = np.zeros((len(names), x.shape[1]))
    np.add.at(totals, idx, x)
    means = totals / counts[:, None]
    omissions = (means.sum(axis=0) - means) / (len(names) - 1)
    weights = np.random.default_rng(seed).multinomial(
        len(names), np.full(len(names), 1 / len(names)), size=draws
    )

    def summary(point, samples):
        return {
            "estimate": point.tolist(),
            "endpoint_percentiles": np.quantile(samples, [0.025, 0.975], axis=0).T.tolist(),
        }

    return {
        "groups": len(names),
        "frames": len(groups),
        "equal_group": summary(means.mean(0), weights @ means / len(names)),
        "omit_one_group": {str(name): row.tolist() for name, row in zip(names, omissions, strict=True)},
        "equal_exposure": summary(x.mean(0), (weights @ totals) / (weights @ counts)[:, None]),
    }


def join(rows, calls):
    """Reconstruct all three-seed medians, including numbers suppressed by a gate."""
    by_name = defaultdict(dict)
    for row in calls:
        group = by_name[row["name"]]
        require(row["seed"] not in group, "Duplicate seed")
        group[row["seed"]] = row
    require(
        len(rows) == len(by_name) and {r["name"] for r in rows} == set(by_name), "Inconsistent sample IDs"
    )
    for r in rows:
        runs = by_name[r["name"]]
        require(set(runs) == {17, 18, 19}, "Missing seed")
        values = [[], []]
        for v in runs.values():
            require(
                (v["group"], v["fold"], v["history"]) == (r["episode"], r["fold"], r["original_history"]),
                "Mismatched exposure",
            )
            camera = v["camera"]
            if r["support"] is None:
                require(camera is None, "Unexpected footprint")
                continue
            require(
                camera
                and 16 * camera["support"] == r["support"]
                and camera["visible"] + camera["blocked"] == camera["support"]
                and camera["visible"] > 0,
                "Changed camera geometry",
            )
            for arr, key in zip(values, ("current_cloud", "cloud"), strict=True):
                arr.append(Fraction(camera[key], camera["visible"]))
        single, history = (median(a) if a else None for a in values)
        require(single == history or r["original_history"] == "paired", "Broken fallback")
        emitted = []
        for mode, p in zip(("cold_existing", "registered"), (single, history), strict=True):
            record = r["modes"][mode]["predictions"].get(PRIMARY)
            if record:
                require(Fraction(*record["ratio"]) == p, "Changed reporting median")
            emitted.append(bool(record))
        yield r, single, history, *emitted


def bad_change(row, single, history):
    """Each pair shares one physical truth, even when only one gate opens."""
    predictions = [(p.numerator, p.denominator) for p in (single, history) if p is not None]
    if single == history:
        return [0, 0]
    weights = [w for w, p in zip((1, -1), (single, history), strict=True) if p is not None]
    choices = [
        sum(w * f for w, f in zip(weights, flags, strict=True))
        for flags in outcomes(row["counts"], row["support"], predictions)
    ]
    return [min(choices), max(choices)]


def group_sd_bounds(groups, intervals):
    """Enclose the sample SD of the group means for every allowed truth.

    For G group means the sample variance equals the sum of squared
    pairwise differences divided by G(G-1). Separately bound each
    distance. Extremes across pairs may not be attainable together.
    """
    by_group = defaultdict(list)
    for g, (a, b) in zip(groups, intervals, strict=True):
        require(a <= b, "Reversed interval")
        by_group[g].append((a, b))
    require(len(by_group) > 1, "Need multiple groups for dispersion")
    lo, hi = np.array([np.mean(v, axis=0) for v in by_group.values()]).T
    i, j = np.triu_indices(len(lo), k=1)
    left = lo[i] - hi[j]
    right = hi[i] - lo[j]
    near = np.maximum(0, np.maximum(left, -right))
    far = np.maximum(abs(left), abs(right))
    return [float(np.sqrt(np.mean(d * d) / 2)) for d in (near, far)]


def evaluate(rows, calls):
    factors = defaultdict(list)
    diagnostics = defaultdict(list)
    blocks = defaultdict(list)
    verified = Counter()
    totals = Counter()
    operational = []
    for r, s, h, a, b in join(rows, calls):
        group = r["episode"]
        totals.update(
            scheduled=1,
            single=a,
            history=b,
            both=a and b,
            neither=not (a or b),
            single_only=a and not b,
            history_only=b and not a,
        )
        emitted_s = s if a else None
        emitted_h = h if b else None
        contrasts = {
            "policies": (emitted_s, emitted_h),
            "estimate_under_single_gate": (emitted_s, h if a else None),
            "estimate_under_history_gate": (s if b else None, emitted_h),
            "gate_on_single_number": (emitted_s, s if b else None),
            "gate_on_history_number": (h if a else None, emitted_h),
        }
        for key, (x, y) in contrasts.items():
            changes = bad_change(r, x, y)
            if key == "policies":
                require(changes == r["cold_minus_registered_bad"], "Policy replay drift")
                lo, hi = changes
                issued = int(a) - int(b)
                operational.append([lo, hi, issued - hi, issued - lo, issued])
                blocks[group].append(changes)
            factors[key].append(changes)
        if s is None:
            totals.update(no_camera=1)
            continue
        bounds = error_change(r["counts"], r["support"], s, h)
        if bounds is None:
            continue
        if r["original_history"] == "paired":
            verified.update([r["gate"]])
            diagnostics["verified_before_veto"].append((group, s != h, bounds))
            if sum(r["counts"][:2]) > 0:
                diagnostics["verified_known_visible"].append((group, s != h, bounds))
            if r["gate"] == "low":
                diagnostics["verified_proven_low"].append((group, s != h, bounds))
        if a and b:
            diagnostics["both_reported"].append((group, s != h, bounds))

    def diagnostic(points):
        groups, changed, limits = zip(*points, strict=True)
        return {
            **paired_bootstrap(groups, limits),
            "group_sd_enclosure_pp": group_sd_bounds(groups, limits),
            "different": sum(changed),
            "different_groups": len({g for g, c in zip(groups, changed, strict=True) if c}),
            "certain_history_wins": sum(lo > 0 for lo, hi in limits),
            "certain_single_wins": sum(hi < 0 for lo, hi in limits),
        }

    sums = np.sum(factors["policies"], axis=0)
    leave_out = []
    for g, vals in blocks.items():
        diff = np.sum(vals, axis=0)
        if diff.any():
            leave_out.append(
                {
                    "episode": g,
                    "n": len(vals),
                    "contribution": diff.tolist(),
                    "without": (sums - diff).tolist(),
                    "remaining": len(rows) - len(vals),
                }
            )
    return {
        **FLAGS,
        "sign": "single_frame_minus_history",
        "counts": dict(totals),
        "verified_obstruction": dict(verified),
        "replay": REPLAY,
        "predictions": REPLAY_SHA,
        "bootstrap_draws": DRAWS,
        "operational_columns_per_100": ["bad_min", "bad_max", "good_min", "good_max", "coverage"],
        "operational": paired_bootstrap([r["episode"] for r in rows], 100 * np.asarray(operational)),
        "influential_groups": leave_out,
        "bad_counts": {k: np.sum(v, axis=0).tolist() for k, v in factors.items()},
        "mae_pp": {k: diagnostic(v) for k, v in diagnostics.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("quorum", "predictions", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    rows = load_json(checked(args.quorum, REPLAY))["rows"]
    calls = load_json(checked(args.predictions, REPLAY_SHA))["frames"]
    save(args.out, evaluate(rows, calls))


if __name__ == "__main__":
    main()
