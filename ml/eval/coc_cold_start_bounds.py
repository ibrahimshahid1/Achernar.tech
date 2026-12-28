"""Sharp shared-truth change bounds for registered and cold-start reports."""

from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction

import numpy as np

from ml.eval import coc_area_bounds as area
from ml.eval import coc_reporting_bounds as bad

POLICIES = ("registered", "cold_existing", "cold_appearance_cut", "hold_on_missing")


def joint_outcomes(counts, support, estimates):
    """Enumerate outcomes for up to two different reports per model seed.

    Preserve the three-estimate limit in the archived reporting module.
    Other replay tools verify its source hash. For a larger union of
    predictions, apply the same integer breakpoints to all six at once
    so every model shares the same unknown camera truth.
    """
    if (
        not 1 <= len(estimates) <= 6
        or support > 512**2
        or any(
            type(p) is not int or type(q) is not int or not 0 <= p <= q <= 128**2 or not q
            for p, q in estimates
        )
    ):
        raise ValueError("Invalid camera estimates")
    if len(estimates) <= 3:
        return bad.outcomes(counts, support, estimates)
    gate = area.bounds(counts, support)["gate"]
    if gate == "high":
        return [(1,) * len(estimates)]
    clear, cloud, blocked = counts
    # Under the historical >30% rule these and only these visible totals
    # can yield a good report. The ambiguous case also admits all bad.
    d = np.arange(max(clear + cloud, (7 * support + 9) // 10), support - blocked + 1, dtype=np.int64)
    intervals = [
        (((4 * p - q) * d + 4 * q - 1) // (4 * q), ((4 * p + q) * d) // (4 * q)) for p, q in estimates
    ]
    seen = np.zeros(1 << len(estimates), dtype=bool)
    seen[-1] = gate == "ambiguous"
    starts = [np.full_like(d, cloud), *(lo for lo, _ in intervals), *(hi + 1 for _, hi in intervals)]
    for c in starts:
        valid = (c >= cloud) & (c <= d - clear)
        code = np.zeros_like(d)
        for j, (lo, hi) in enumerate(intervals):
            code |= ((c < lo) | (c > hi)).astype(np.int64) << j
        seen |= np.bincount(code[valid], minlength=len(seen)) > 0
    return [tuple((code >> j) & 1 for j in range(len(estimates))) for code in np.flatnonzero(seen)]


def outcomes(rows):
    """Build one admissible bad/good matrix, shared across routes and seeds."""
    first = rows[0]
    if len({r["seed"] for r in rows}) != len(rows) or any(
        (r["counts"], r["support"], r["episode"]) != (first["counts"], first["support"], first["episode"])
        for r in rows
    ):
        raise ValueError("Shared image truth changed")
    estimates = [[r["outcomes"][arm]["estimate_counts"] for r in rows] for arm in POLICIES]
    released = np.array([[p is not None for p in calls] for calls in estimates], dtype=bool)
    fractions = [[Fraction(*p) if p is not None else None for p in calls] for calls in estimates]
    unique = sorted({p for calls in fractions for p in calls if p is not None})
    if unique:
        codes = joint_outcomes(
            first["counts"], first["support"], [(p.numerator, p.denominator) for p in unique]
        )
        flags = np.array(codes, dtype=bool)
        indices = {p: i + 1 for i, p in enumerate(unique)}
        matrix = np.column_stack([np.zeros(len(codes), bool), flags])
        mapping = [[indices.get(p, 0) for p in calls] for calls in fractions]
        return released, matrix[:, mapping]
    return released, np.zeros((1, len(POLICIES), len(rows)), bool)


def describe_rows(rows):
    return {
        "calls": len(rows),
        "images": len({r["name"] for r in rows}),
        "episodes": len({r["episode"] for r in rows}),
        "gates": dict(Counter(r["gate"] for r in rows)),
        "images_by_gate": {
            k: len({r["name"] for r in rows if r["gate"] == k})
            for k in ("high", "low", "ambiguous", "missing")
        },
    }


def describe_policies(rows):
    """Aggregate minima and maxima per image, after fixing all operational decisions."""
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["name"]].append(r)
    bounds = {k: defaultdict(lambda: np.zeros(2, np.int64)) for k in POLICIES}
    exact_counts = {k: Counter() for k in POLICIES}
    for group in grouped.values():
        released, f = outcomes(group)
        old = f[:, 0]
        admitted = released[0]
        for i, k in enumerate(POLICIES):
            new = f[:, i]
            current = released[i]
            new_only = current & ~admitted
            removed = ~current & admitted
            both = current & admitted
            exact_counts[k].update(
                added_releases=int(new_only.sum()),
                withdrawn_releases=int(removed.sum()),
                jointly_released=int(both.sum()),
            )
            totals = {
                "wrong": new.sum(1),
                "wrong_change": new.sum(1) - old.sum(1),
                "new_bad_reports": (new & ~old).sum(1),
                "removed_bad_reports": (old & ~new).sum(1),
                "added_release_bad": new[:, new_only].sum(1),
                "withdrawn_release_bad": old[:, removed].sum(1),
                "common_release_new_bad": (new[:, both] & ~old[:, both]).sum(1),
                "common_release_removed_bad": (old[:, both] & ~new[:, both]).sum(1),
            }
            for key, values in totals.items():
                bounds[k][key] += (values.min(), values.max())
            exact_counts[k].update(
                certain_bad=int(new.all(0).sum()), certain_good=int((current & ~new.any(0)).sum())
            )
    summary = {}
    for k in POLICIES:
        retained = [r for r in rows if r["outcomes"][k]["estimate_counts"] is not None]
        high = [r for r in rows if r["gate"] == "high"]
        by_image = defaultdict(list)
        for r in high:
            by_image[r["name"]].append(r["outcomes"][k]["estimate_counts"] is not None)
        summary[k] = dict(
            **describe_rows(retained),
            **dict(exact_counts[k]),
            bounds={key: value.tolist() for key, value in bounds[k].items()},
            abstentions=dict(Counter(a for r in rows for a in r["outcomes"][k]["abstain"])),
            high_stability={
                "images": len(by_image),
                "any_report": sum(any(v) for v in by_image.values()),
                "majority_report": sum(2 * sum(v) > len(v) for v in by_image.values()),
                "all_report": sum(all(v) for v in by_image.values()),
            },
        )
    return {"population": describe_rows(rows), "policies": summary}
