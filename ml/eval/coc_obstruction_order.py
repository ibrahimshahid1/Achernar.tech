"""Development-only ranks from disjoint obstruction intervals.

Only survey counts in the training folds determine pair order. A score
compares a camera with the training distribution. It is not a probability.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from ml.eval import coc_area_bounds as area
from ml.eval import coc_risk as risk
from ml.eval import coc_sensor_texture as texture


def pairs(rows, truth, *, certain_only):
    """Strictly ordered exposure pairs, one unit per unordered pair of episodes."""
    if not rows or len({r["name"] for r in rows}) != len(rows):
        raise ValueError("Need distinct training exposures")
    low, high, size, gate = [], [], [], []
    for row in rows:
        r = truth[row["name"]]
        proof = area.bounds(r["counts"], r["support"])
        if proof["gate"] != row["gate"] or r["support"] > 512**2 or not row["group"]:
            raise ValueError("Incorrect area proof or episode")
        low.append(r["counts"][2])
        high.append(r["support"] - sum(r["counts"][:2]))
        size.append(r["support"])
        gate.append(row["gate"])
    groups = np.unique([r["group"] for r in rows], return_inverse=True)[1]
    # A strict comparison of integers excludes equality without rounding.
    n = np.array(size, dtype=np.int64)
    comparable = np.outer(low, n) > np.outer(n, high)
    if certain_only:
        comparable &= np.outer(np.array(gate) == "high", np.array(gate) == "low")
    i, j = np.nonzero(comparable & (groups[:, None] != groups))
    keys = np.sort(np.stack([groups[i], groups[j]], axis=1), axis=1)
    _, reverse, sizes = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    weight = 1.0 / sizes[reverse.ravel()]
    return i, j, weight


def fit(x, ordered):
    """Penalized pairwise logistic regression with zero intercept."""
    x = np.asarray(x, dtype=float)
    i, j, weights = map(np.asarray, ordered)
    if (
        x.ndim != 2
        or not min(x.shape)
        or not np.isfinite(x).all()
        or i.ndim != 1
        or not len(i)
        or not i.shape == j.shape == weights.shape
        or i.dtype.kind not in "iu"
        or j.dtype.kind not in "iu"
        or min(i.min(), j.min()) < 0
        or max(i.max(), j.max()) >= len(x)
        or (i == j).any()
        or not np.isfinite(weights).all()
        or (weights <= 0).any()
    ):
        raise ValueError("Need finite features and valid weighted comparisons")
    center, scale = x.mean(0), x.std(0)
    scale[scale < 1.0e-8] = 1.0
    delta = (x[i] - x[j]) / scale
    w = weights / weights.sum()
    ridge = risk.REGULARIZATION
    beta = np.zeros(x.shape[1])

    def loss(b):
        return w @ np.logaddexp(0.0, -(delta @ b)) + 0.5 * ridge * (b @ b)

    for _ in range(80):
        p = np.exp(-np.logaddexp(0.0, delta @ beta))
        grad = ridge * beta - delta.T @ (w * p)
        if abs(grad).max() < 1.0e-8:
            return {
                "center": center.tolist(),
                "scale": scale.tolist(),
                "coef": beta.tolist(),
                "loss": float(loss(beta)),
                "gradient": float(abs(grad).max()),
                "ridge": ridge,
            }
        curvature = delta.T @ (delta * (w * p * (1.0 - p))[:, None]) + ridge * np.eye(len(beta))
        step = np.linalg.solve(curvature, grad)
        before = loss(beta)
        for k in range(20):
            trial = beta - step * 2.0**-k
            if loss(trial) <= before + 1.0e-13:
                beta = trial
                break
        else:
            raise ValueError("Failed to descend")
    raise ValueError("Fit failed to converge")


def raw(x, model):
    values = ((x - model["center"]) / model["scale"]) @ model["coef"]
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite camera score")
    return values


def features(rows, source):
    """Permit history features only when a pair was verified upstream."""
    for r in rows:
        ref = source[r["name"]]
        if (ref["status"] == "paired") != (ref["persistence"] is not None):
            raise ValueError("Unverified or missing history features")
    data, live = texture.matrix(rows, source)
    if (
        data["appearance"].shape != (len(rows), 9)
        or data["persistence"].shape != (len(rows), 13)
        or not np.isfinite(data["persistence"]).all()
    ):
        raise ValueError("Invalid camera feature table")
    return data, live


def train(rows, x, truth, certain_only):
    i, j, w = pairs(rows, truth, certain_only=certain_only)
    if not len(i):
        return None
    model = fit(x, (i, j, w))
    used = set(i) | set(j)
    return {
        "model": model,
        "training": sorted(raw(x, model).tolist()),
        "n": len(rows),
        "pairs": len(i),
        "episode_pairs": round(w.sum()),
        "used": dict(Counter(rows[k]["gate"] for k in sorted(used))),
        "pair_types": dict(
            Counter(rows[a]["gate"] + ">" + rows[b]["gate"] for a, b in zip(i, j, strict=True))
        ),
    }


def calibrate(x, spec, budgets):
    """Compare with this route's training scores. Exact ties never raise a warning."""
    values = raw(x, spec["model"])
    training = np.array(spec["training"])
    if (
        training.ndim != 1
        or not len(training)
        or (np.diff(training) < 0).any()
        or not np.isfinite(training).all()
    ):
        raise ValueError("Invalid calibration distribution")
    percentile = np.searchsorted(training, values, side="left") / len(training)
    return percentile, {b: values > risk.threshold(training, b) for b in budgets}


ROUTES = ("appearance", "routed_current", "persistence")


def models(train_rows, source, truth, budgets, *, certain_only):
    x, paired = features(train_rows, source)
    subset = [r for r, keep in zip(train_rows, paired, strict=True) if keep]
    current = train(train_rows, x["appearance"], truth, certain_only)
    if current is None:
        raise ValueError("No current comparisons")
    # If even the smallest training tail is empty, fall back on all exposures.
    routes = {"appearance": current}
    for k in ROUTES[1:]:
        routes[k] = (
            train(subset, x[k][paired], truth, certain_only) if len(subset) * min(budgets) >= 100 else None
        )
    return routes


def evaluate(rows, source, specs, budgets):
    """No target or assessment population statistic enters this decision."""
    x, live = features(rows, source)
    rank, flag = calibrate(x["appearance"], specs["appearance"], budgets)
    answer = {"appearance": (rank, flag)}
    for k in ROUTES[1:]:
        values = rank.copy()
        marks = {b: flag[b].copy() for b in budgets}
        if specs[k] is not None and live.any():
            ranks, flags = calibrate(x[k][live], specs[k], budgets)
            values[live] = ranks
            for b in budgets:
                marks[b][live] = flags[b]
        answer[k] = values, marks
    return answer
