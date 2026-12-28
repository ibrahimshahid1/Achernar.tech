"""Sensitivity of the public development comparison to errors in reviewer proposals.

This is a post-review calculation. Never distribute its inputs or outputs
to a blind reader. It neither labels pixels nor estimates an error rate.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import io
import math
from pathlib import Path

import numpy as np

from ml.eval.coc_campaign import ORDER, REVISION, digest, load_json, require, save


def feasible(counts, support, additions, budget):
    """Attainable integer cloud counts for each possible visible denominator.

    At most budget of the additions can change class. For a completion to
    be feasible, the sum of its shortfalls from the proposed class counts
    (after subtracting permanent labels) must fit that budget. Every such
    histogram can be attained by keeping min(proposed, actual) in each
    class, transferring the deficits and filling the unconstrained pixels.
    """
    require(len(counts) == len(additions) == 3
            and all(type(x) is int and x >= 0 for x in (*counts, *additions, budget, support))
            and sum(counts) + sum(additions) <= support <= 512**2 and sum(counts[:2]) > 0
            and budget <= sum(additions), "Invalid error budget or counts")
    sky, cloud, blocked = counts
    p_sky, p_cloud, p_block = additions
    minimum = sky + cloud + max(0, p_sky + p_cloud - budget)
    maximum = support - blocked - max(0, p_block - budget)
    n = np.arange(minimum, maximum + 1, dtype=np.int64)
    # A proposed obstruction that must become visible uses one reassignment.
    left = budget - np.maximum(0, p_block - (support - blocked - n))
    low = cloud + np.maximum(0, p_cloud - left)
    high = n - sky - np.maximum(0, p_sky - left)
    return n, low, high


def uncertain(piece, additions, budget):
    """Exact endpoints over pixel assignments, retaining one truth across seeds."""
    n, low, high = feasible(piece["counts"], piece["support"], additions, budget)
    models = piece["predictions"]
    require(0 < len(models) <= 3 and all(
        all(type(k) is int for k in (a, b, d)) and 0 <= min(a, b) <= max(a, b) <= d <= 128**2
        and d > 0 and math.isfinite(w) and w > 0 for a, b, d, w in models), "Invalid model counts")
    # The weighted loss difference is piecewise linear. Only interval ends
    # and the closest attainable ratios on each side of a knot can matter.
    floor, ceil = float(np.min(low/n)), float(np.max(high/n))
    points = {floor, ceil}
    knots = {(k, d) for a, b, d, _ in models for k in (a, b)}
    for k, d in knots:
        if not floor < k/d < ceil:
            continue
        below = np.minimum(high, k*n//d)
        above = np.maximum(low, (k*n+d-1)//d)
        left, right = below >= low, above <= high
        if np.any(left):
            points.add(float(np.max(below[left]/n[left])))
        if np.any(right):
            points.add(float(np.min(above[right]/n[right])))
    values = [math.fsum(100*w*(abs(q-b/d)-abs(q-a/d)) for a, b, d, w in models)
              for q in points]
    return min(values), max(values)


def summarize(study, additions, groups, percent):
    """The corruption bound applies separately to the proposed pixels in each image."""
    require(type(percent) is int and 0 <= percent <= 100, "Use an integer percent")
    lo, hi = study["free"]
    contributions = defaultdict(lambda: [0., 0.])
    for ident, p in study["parts"].items():
        if ident not in additions:
            continue
        counts = additions[ident]
        low, high = uncertain(p, counts, sum(counts)*percent//100)
        left = low-p["before"][0]
        right = p["before"][1]-high
        require(min(left, right) >= -1e-9, "Proposals changed the original camera support")
        lo += left
        hi -= right
        contributions[groups[ident]][0] += left
        contributions[groups[ident]][1] += right
    return [lo, hi], contributions


def drop_groups(bounds, effects, count):
    """Allow complete failure on any count episodes. Keep their original data and weights."""
    lo, hi = bounds
    require(type(count) is int and count >= 0, "Expected nonnegative episode count")
    # The two extremes can occur on different sets of nights.
    for j, sign in enumerate((-1, 1)):
        changes = sorted((max(0, e[j]) for e in effects.values()), reverse=True)
        if sign < 0:
            lo -= math.fsum(changes[:count])
        else:
            hi += math.fsum(changes[:count])
    return [lo, hi]


def planning(bounds, remaining):
    """Optimistic lower limits on extra full images required to exclude zero.

    For each endpoint the biggest possible change of an image is its
    original interval width. No empirical likelihood enters this bound.
    Locked boundary pixels could make the actual gain smaller.
    """
    lo, hi = bounds
    widths = sorted(remaining, reverse=True)
    require(lo <= hi and all(math.isfinite(w) and w >= 0 for w in widths), "Invalid comparison")
    gains = [math.fsum(widths[:i]) for i in range(len(widths)+1)]
    return dict(images=len(widths), max_width_removed_pp=gains[-1],
                min_images_for_temporal_advantage=next((i for i, g in enumerate(gains) if g > hi+1e-9), None),
                min_images_for_current_advantage=next((i for i, g in enumerate(gains) if g > -lo+1e-9), None),
                optimistic_width_pp={str(k): max(0., hi-lo-gains[k]) for k in (0, 10, 15, 25, 50, 100, len(widths))
                                     if k < len(gains)})


def study(score, priority, receipt):
    issued = (score / "verification.json").read_bytes()
    require(digest(issued) == receipt, "Calculator verification receipt changed")
    audit = load_json(issued)
    blob = (score / "study.js").read_bytes()
    order = priority.read_bytes()
    require(digest(blob) == audit["files"]["study.js"] and digest(order) == audit["inputs"]["order"] == ORDER
            and audit["inputs"]["revision"] == REVISION and audit["dev_only"] is True
            and audit["training_approved"] is audit["runtime_eligible"] is False,
            "Unexpected cohort or review packet")
    data = load_json(blob.removeprefix(b"const STUDY=").removesuffix(b";\n"))
    rows = list(csv.DictReader(io.StringIO(order.decode())))
    top = rows[:50]
    require(len(rows) == 248 and set(data["ids"]) == {r["public_id"] for r in top},
            "Priority image set changed")
    groups = {r["public_id"]: r["episode"] for r in top}
    widths = [float(r["width_removed"]) for r in rows]
    base = data["studies"]["original"]
    require(all(abs(base["parts"][r["public_id"]]["gain"] - widths[i]) < 1.e-9 for i, r in enumerate(top)),
            "Unexpected priority gains")
    result = {}
    for name, comparison in data["studies"].items():
        scenarios = {}
        for key, marks in data["presets"].items():
            curve = {}
            for pct in (0, 1, 5, 10, 20, 25, 50, 100):
                pair, effects = summarize(comparison, marks, groups, pct)
                if pct == 0:
                    require(np.allclose(pair, audit["expected"][key][name], atol=1.e-9, rtol=0),
                            "Clean proposals fail to reproduce the verified calculator")
                    episodes = {str(i): drop_groups(pair, effects, i) for i in (1, 2, 5, 10)}
                else:
                    require(previous[0] >= pair[0]-1.e-9 and previous[1] <= pair[1]+1.e-9,
                            "Non-nested corruption sensitivity")
                previous = curve[str(pct)] = pair
            require(np.allclose(curve["100"], comparison["free"], atol=1.e-9, rtol=0),
                    "Unrestricted changes must reproduce the producer-only interval")
            scenarios[key] = dict(max_percent_per_image=curve, failed_episodes=episodes)
        result[name] = scenarios
    full = result["original"]["majority"]["max_percent_per_image"]
    plans = {k: planning(v, widths[50:]) for k, v in full.items()}
    return dict(dev_only=True, training_approved=False, runtime_eligible=False, verification=receipt,
                source=digest(Path(__file__).read_bytes()), groups=len(set(groups.values())), scenarios=result,
                ideal_extension_after_50=plans, ideal_from_publisher=planning(base["free"], widths))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--score", type=Path, required=True)
    cli.add_argument("--priority", type=Path, required=True)
    cli.add_argument("--verification-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    save(args.out, study(args.score, args.priority, args.verification_sha256))


if __name__ == "__main__":
    main()
