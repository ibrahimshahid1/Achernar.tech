"""Paired COC scores on the original human annotation grid.

Keep the truth fixed while varying the model input resolution. A pixel's
distance to the edge of a partial annotation is a geometric diagnostic,
not a claim about the physical thickness of clouds or contamination.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from ml.coc import CLASS_NAMES, IGNORE_INDEX

SKY, CLOUD, CONTAMINATION = (CLASS_NAMES.index(k) for k in ("sky", "cloud", "contamination"))

# Each row stores a row-major 3x3 confusion matrix, three prediction counts
# on interior contamination, summed log loss and confident contamination→sky.
FIELDS = 14


def interior(mask):
    """Full 9 by 9 square of contamination, including the center."""
    if mask.ndim != 2 or min(mask.shape) < 9:
        raise ValueError("Expected a 2-D mask spanning at least nine pixels")
    # An integral image avoids allocating 81 copies of the native label map.
    x = np.pad(mask == CONTAMINATION, ((5, 4), (5, 4)))
    s = x.cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32)
    return s[9:, 9:] - s[:-9, 9:] - s[9:, :-9] + s[:-9, :-9] == 81


def project(logits, shape, mode):
    """Interpolate the logits, never the human labels or class decisions."""
    if mode not in ("bilinear", "nearest-exact"):
        raise ValueError("Unsupported logit projection")
    return F.interpolate(logits, size=shape, mode=mode,
                         align_corners=False if mode == "bilinear" else None)


def image_counts(logits, mask, inside):
    """Sufficient statistics over labeled coordinates for a single image."""
    if logits.shape != (3, *mask.shape) or inside.shape != mask.shape or inside.dtype != np.bool_:
        raise ValueError("Mismatched native grids")
    if np.any(inside & (mask != CONTAMINATION)):
        raise ValueError("Interior support extends outside contamination labels")
    valid = mask != IGNORE_INDEX
    truth = mask[valid].astype(np.int64)
    if not np.isin(truth, (SKY, CLOUD, CONTAMINATION)).all():
        raise ValueError("Unknown label")
    scores = logits.permute(1, 2, 0)[torch.from_numpy(valid)]
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite model scores")
    logp = scores.log_softmax(dim=1)
    best, pred = logp.max(dim=1)
    y = pred.numpy()
    cm = np.bincount(3 * truth + y, minlength=9)
    center = np.bincount(y[inside[valid]], minlength=3)
    loss = -logp[torch.arange(len(y)), torch.from_numpy(truth)].sum(dtype=torch.float64).item()
    confident = np.sum((truth == CONTAMINATION) & (y == SKY) & (best.numpy() >= np.log(0.8)))
    return np.r_[cm, center, loss, confident]


def _ratio(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=np.float64), where=b > 0)


def metrics(counts):
    """Support both one pooled row and a batch of bootstrap rows."""
    cm = counts[..., :9].reshape(*counts.shape[:-1], 3, 3)
    true = cm.sum(-1)
    pred = cm.sum(-2)
    diagonal = cm.diagonal(axis1=-2, axis2=-1)
    iou = _ratio(diagonal, true + pred - diagonal)
    c = CONTAMINATION
    support = true[..., c]
    center = counts[..., 9:12]
    rim = cm[..., c, :] - center
    total = true.sum(-1)
    return {
        "contamination_iou": iou[..., c],
        "contamination_recall": _ratio(diagonal[..., c], support),
        "contamination_precision": _ratio(diagonal[..., c], pred[..., c]),
        "contamination_to_sky": _ratio(cm[..., c, SKY], support),
        "confident_to_sky": _ratio(counts[..., 13], support),
        "interior_recall": _ratio(center[..., c], center.sum(-1)),
        "boundary_recall": _ratio(rim[..., c], rim.sum(-1)),
        "cloud_recall": _ratio(diagonal[..., CLOUD], true[..., CLOUD]),
        "sky_recall": _ratio(diagonal[..., SKY], true[..., SKY]),
        "mean_iou": _ratio(np.nansum(iou, axis=-1), np.isfinite(iou).sum(-1)),
        "nll": _ratio(counts[..., 12], total),
    }


def _value(x):
    return float(x) if np.isfinite(x) else None


def describe(counts):
    """Counts cover seed-pixel observations, not independent images."""
    return {"confusion": counts[:9].astype(int).reshape(3, 3).tolist(),
            "interior_predictions": counts[9:12].astype(int).tolist(),
            "confident_to_sky_count": int(counts[13]),
            "metrics": {k: _value(v) for k, v in metrics(counts).items()}}


def compare(left, right, *, draws=10000):
    """Paired seed × episode × field arrays. Resample episodes, never pixels."""
    if (left.ndim != 3 or left.shape != right.shape or left.shape[2] != FIELDS
            or min(left.shape) <= 0 or not np.isfinite([left, right]).all()):
        raise ValueError("Expected complete matched episode scores")
    for x in (left, right):
        cm = x[..., :9].reshape(*x.shape[:2], 3, 3)
        if (np.any(x < 0) or np.any(x[..., 9:12] > cm[..., CONTAMINATION, :])
                or np.any(x[..., 13] > cm[..., CONTAMINATION, SKY])):
            raise ValueError("Invalid native count support")
        for per_episode in (cm.sum(-1), x[..., 9:12].sum(-1)):
            if not (per_episode == per_episode[0]).all():
                raise ValueError("Label support differs across seeds")
    for slot in (slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 12)):
        if not np.array_equal(left[..., slot].sum(-1), right[..., slot].sum(-1)):
            raise ValueError("Label support differs between methods")

    def changes(a, b):
        first, second = metrics(a), metrics(b)
        return {key: second[key] - first[key] for key in first}

    by_seed = changes(left.sum(1), right.sum(1))
    before, after = left.sum(0), right.sum(0)
    delta = changes(before.sum(0), after.sum(0))
    n = len(before)
    intervals, valid_draws = {}, {}
    if n >= 2:
        weights = np.random.default_rng(17).multinomial(n, np.full(n, 1/n), size=draws)
        for key, v in changes(weights @ before, weights @ after).items():
            valid = v[np.isfinite(v)]
            valid_draws[key] = len(valid)
            intervals[key] = np.quantile(valid, [.025, .975]).tolist() if len(valid) else None
    key = "contamination_iou"
    interval = intervals.get(key)
    return {"episodes": n, "delta": {k: _value(v) for k, v in delta.items()},
            "delta_by_seed": {k: [_value(v) for v in vs] for k, vs in by_seed.items()},
            "paired_95": intervals, "valid_draws": valid_draws,
            "consistent_iou_gain": bool(interval and interval[0] > 0 and np.all(by_seed[key] > 0))}
