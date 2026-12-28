"""Recover the *known* part of a camera interval after hiding survey pixels.

Inputs are aggregate counts after the drawings have been sealed. No unknown
label is assumed, and no proposed class is tuned or accepted here.
"""
from __future__ import annotations

from functools import lru_cache
import math

import numpy as np

from ml.eval import coc_camera_bounds as bounds, coc_campaign as c, coc_review_robustness as sensitivity


PROTOCOL = "7f977cc2d095dc72c8f8bacf2c599a8936053df20be9075b58f0ae179cf6aafb"
METHODS = ("complete", "majority", "supported", "strict", "nearest", "matched_supported")
BUDGETS = (0, 5, 10)
EPSILON = 1.e-9


def loss_range(part, counts):
    models = part["predictions"]
    return bounds.identify(counts, part["support"], [m[:3] for m in models], [m[3] for m in models])["free"]


def excess(reference, proposed):
    """Length excluded at either endpoint, before cancellation across images."""
    low = max(0., proposed[0]-reference[0])
    high = max(0., reference[1]-proposed[1])
    # Measure displacement of the endpoints even when intervals are disjoint.
    return low + high


def histogram(table):
    """Account separately for abstentions and errors that swap equal areas."""
    t = np.asarray(table)
    c.require(t.shape == (3, 4) and t.dtype.kind in "iu" and np.all((0 <= t) & (t <= 512**2)),
              "Invalid concealed counts")
    return (t.sum(1).tolist(), tuple(t[:, :3].sum(1).tolist()),
            tuple(t[:, :3].sum(0).tolist()), int(t[:, :3].sum()-np.trace(t)))


def evaluate(part, tests):
    """Keep the hidden buffer out of all readings. Put it back for scoring."""
    known = part["counts"]
    held, _, _, _ = histogram(tests["complete"])
    fixed = [n-h for n, h in zip(known, held, strict=True)]
    c.require(sum(held) and min(fixed) >= 0 and sum(fixed[:2]), "No fixed visible survey region")
    blank = dict(part, counts=fixed)
    masked = loss_range(part, fixed)

    @lru_cache(maxsize=None)
    def interval(addition, budget):
        total = [a+b for a, b in zip(fixed, addition, strict=True)]
        if not budget:
            loss = loss_range(part, total)
            clear, cloud, obstruction = total
            visible = part["support"]-obstruction
            sky = [cloud/visible, 1-clear/visible]
        else:
            loss = sensitivity.uncertain(blank, list(addition), budget)
            n, lo, hi = sensitivity.feasible(fixed, part["support"], list(addition), budget)
            sky = [float(np.min(lo/n)), float(np.max(hi/n))]
        c.require(excess(loss, masked) < EPSILON, "Restoring cells widened the masked range")
        return loss, sky

    full, _ = interval(tuple(held), 0)
    c.require(np.allclose(full, part["before"], rtol=0, atol=EPSILON), "Survey reference changed")
    result = {}
    for method in METHODS:
        same, subset, predicted, wrong = histogram(tests[method])
        c.require(same == held, "Different control region")
        actual, actual_sky = interval(subset, 0)
        c.require(excess(full, actual) < EPSILON, "Survey subset excluded published endpoints")
        trials = {}
        for pct in BUDGETS:
            budget = sum(predicted)*pct//100
            restored, sky = interval(predicted, budget)
            error = excess(actual, restored)
            sky_error = 100 * excess(actual_sky, sky)
            incompatible = min(restored[1], actual[1]) < max(restored[0], actual[0])-EPSILON
            if wrong <= budget:
                c.require(max(error, sky_error) < EPSILON, "Admissible restoration lost reference")
            trials[str(pct)] = dict(restored=restored, excess_pp=error if error > EPSILON else 0.,
                                    disjoint=incompatible, sky_shift_pp=sky_error if sky_error > EPSILON else 0.,
                                    errors_over_budget=wrong > budget)
        result[method] = dict(assigned=sum(predicted), wrong=wrong, reference=actual, trials=trials)
    return dict(hidden=sum(held), masked=masked, survey=full, methods=result)

def aggregate(rows, baseline):
    """Unselected frames stay fixed, with the original episode and seed weights."""
    def combine(changed):
        pairs = list(changed)
        c.require(len(rows) == len(pairs), "Incomplete counterfactual")
        return [base + math.fsum(p[i]-row["survey"][i] for p, row in zip(pairs, rows, strict=True))
                for i, base in enumerate(baseline)]

    masked = combine(r["masked"] for r in rows)
    answer = {}
    for method in METHODS:
        values = [r["methods"][method] for r in rows]
        trials = {}
        for budget in BUDGETS:
            key = str(budget)
            tests = [r["trials"][key] for r in values]
            trials[key] = dict(
                range=combine(t["restored"] for t in tests),
                excess_pp=math.fsum(t["excess_pp"] for t in tests),
                excludes_endpoint=sum(t["excess_pp"] > 0 for t in tests),
                excludes_sky_endpoint=sum(t["sky_shift_pp"] > 0 for t in tests),
                disjoint=sum(t["disjoint"] for t in tests),
                errors_over_budget=sum(t["errors_over_budget"] for t in tests),
            )
        answer[method] = dict(
            images=sum(bool(r["assigned"]) for r in values),
            assigned=sum(r["assigned"] for r in values), wrong=sum(r["wrong"] for r in values),
            reference=combine(r["reference"] for r in values), trials=trials)
    return dict(images=len(rows), pixels=sum(r["hidden"] for r in rows), survey=baseline, masked=masked,
                methods=answer)


def check(study, frames, records):
    c.require(set(frames) == set(records) and frames, "Missing control data")
    pilot = {r["episode"] for r in records.values() if r["rank"] <= 50}
    results = {}
    for ident, row in frames.items():
        entry, part = records[ident], study["parts"][ident]
        c.require(entry["original"] == part["counts"] and entry["episode"] == row["episode"]
                  and entry["rank"] == row["rank"] and entry["support"] == part["support"]
                  and all(entry["hidden"][k] == row["matrix"][k] for k in METHODS if k in entry["hidden"]),
                  "Inconsistent control sample")
        if sum(row["anchors"][:2]) and sum(row["hidden"]):
            result = evaluate(part, row["matrix"])
            c.require(result["hidden"] == sum(row["hidden"]), "Incorrect control count")
            results[ident] = result
    selections = dict(all=list(results), pilot=[k for k in results if records[k]["rank"] <= 50])
    if len(records) > 50:
        selections["additional"] = [k for k in results if records[k]["rank"] > 50]
        selections["other_episodes"] = [k for k in results if records[k]["episode"] not in pilot]
    return {name: aggregate([results[k] for k in keys], study["free"]) for name, keys in selections.items()}
