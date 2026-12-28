"""Exploratory model agreement and abstention on already recorded public images.

For each image, take the median of the allowed cloud estimates only. Never
fill in an abstaining model with another prediction. Supporting seeds describe
model variability on a single observation, not additional observations.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import json
from pathlib import Path
from statistics import median

from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_area_bounds as area, coc_preserve_warnings as warnings
from ml.train import coc_folds as folds

QUORUMS = (1, 2, 3)
SPREADS = (100, 25, 10)


def combine(records, quorum, max_spread):
    """Apply a joint eligibility rule with no access to producer coverage."""
    if quorum not in QUORUMS or max_spread not in SPREADS:
        raise ValueError("Unknown policy")
    if (len(records) != len(folds.SEEDS) or {r["seed"] for r in records} != set(folds.SEEDS)
            or len({(r["name"], r["group"], r["history"]) for r in records}) != 1):
        raise ValueError("Incompatible model calls")
    accepted = [r["camera"] for r in records if "screen" in r["admit"]]
    if len(accepted) < quorum:
        return None
    if not all(c is not None and len(c) == 3 and all(type(x) is int for x in c)
               and c[2] > 0 and 0 <= min(c[:2]) <= max(c[:2]) <= c[2] for c in accepted):
        raise ValueError("Malformed allowed estimate")
    xs = [Fraction(b, n) for _, b, n in accepted]
    if max(xs)-min(xs) > Fraction(max_spread, 100):
        return None
    return median(xs)


def truth_bounds(counts, support, prediction):
    """Is a report necessarily bad, necessarily good or unresolved?

    A violation is >30 percent blocked or >25 pp absolute error. With known
    blocked pixels fixed, the largest visible count d gives the widest true
    cloud-fraction interval. The tolerated interval has length d/2 in cloud
    counts. For d >= 2 it meets the feasible integer interval iff it contains
    a feasible integer. For d == 1 there is no smaller positive denominator.
    """
    gate = area.bounds(counts, support)["gate"]
    clear, cloud, blocked = counts
    if not isinstance(prediction, Fraction) or not 0 <= prediction <= 1:
        raise ValueError("Expected an exact fraction")
    if gate == "high":
        return "bad"
    d = support-blocked
    lo, hi = (prediction-Fraction(1, 4))*d, (prediction+Fraction(1, 4))*d
    if max(cloud, -(-lo.numerator//lo.denominator)) > min(d-clear, hi.numerator//hi.denominator):
        return "bad"
    if gate == "low" and lo <= cloud and hi >= d-clear:
        return "good"
    return "unknown"


def evaluate(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["name"]].append(r)
    policies = {f"q{q}_span{span}": (q, span) for q in QUORUMS for span in SPREADS}
    policies.update({f"seed{seed}": (seed, None) for seed in folds.SEEDS})
    totals = {k: Counter() for k in policies}
    selected = []
    for name in sorted(groups):
        items = groups[name]
        first = items[0]
        if any((r["counts"], r["support"]) != (first["counts"], first["support"]) for r in items):
            raise ValueError("Inconsistent camera support")
        output = {}
        for k, (required, spread) in policies.items():
            if spread is None:
                row = next(r for r in items if r["seed"] == required)
                prediction = Fraction(*row["camera"][1:]) if "screen" in row["admit"] else None
            else:
                prediction = combine(items, required, spread)
            if prediction is None:
                continue
            status = truth_bounds(first["counts"], first["support"], prediction)
            totals[k]["issued"] += 1
            totals[k][status] += 1
            totals[k]["temporal"] += first["history"] == "paired"
            output[k] = dict(estimate=float(prediction), outcome=status)
        selected.append(dict(name=name, group=first["group"], reports=output))
    summaries = {}
    for k, counts in totals.items():
        summaries[k] = dict(images=len(groups), issued=counts["issued"], temporal=counts["temporal"],
                            certain_good=counts["good"], certain_bad=counts["bad"],
                            uncertain=counts["unknown"], declined=len(groups)-counts["issued"])
    return summaries, selected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--warnings", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    study = json.loads(args.warnings.read_bytes())
    if (study["dev_only"] is not True or study["runtime_eligible"] is not False
            or study["final_test_used"] is not False or study["selected_after_inspection"] is not True
            or study["inputs"][Path(warnings.__file__).name] != sha256_file(Path(warnings.__file__))):
        raise ValueError("Wrong release study")
    summary, rows = evaluate(study["rows"])
    if len(rows) != 645 or len({r["group"] for r in rows}) != 137:
        raise ValueError("Changed cohort")
    with args.out.open("x") as f:
        json.dump(dict(dev_only=True, runtime_eligible=False, final_test_used=False,
                       selected_after_inspection=True, summary=summary, rows=rows,
                       warnings=sha256_file(args.warnings), source=sha256_file(Path(__file__))),
                  f, allow_nan=False, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
