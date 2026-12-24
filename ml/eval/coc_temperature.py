"""Scalar temperature, reliability and selective risk for labeled COC pixels.

Inputs are flat arrays of labeled pixels. Callers must remove ignored targets
and preserve the episode index for every pixel. Temperatures are fitted on a
separate partition, never by optimizing validation ECE.
"""
from __future__ import annotations

import numpy as np

BINS = 15
BOUNDS = (0.05, 20.0)
# First three spans hold per-bin sample counts, correct counts and confidence
# sums. The trailing entries are additive over pixels and over episodes.
COUNT = slice(0, BINS)
CORRECT = slice(BINS, 2 * BINS)
PROB = slice(2 * BINS, 3 * BINS)
NLL, BRIER, CONFIDENT, MISSED = range(3 * BINS, 3 * BINS + 4)


def _inputs(logits, truth):
    y = np.asarray(truth)
    x = np.asarray(logits, dtype=np.float64)
    if (x.shape != (y.size, 3) or y.ndim != 1 or not y.size or y.dtype.kind not in "iu"
            or not np.isfinite(x).all() or y.min() < 0 or y.max() > 2):
        raise ValueError("Expected finite three-class logits and nonempty labeled pixels")
    return x - x.max(axis=1, keepdims=True), y


def fit_temperature(logits, truth):
    """Minimize unweighted NLL by bisection in inverse temperature.

    The derivative is E[logit] - logit[truth], and its derivative is
    the nonnegative logit variance. Subtract the row maximum for stability.
    """
    x, y = _inputs(logits, truth)
    target = x[np.arange(len(y)), y].mean()
    # One logit per pixel is zero. Its exponential is one at every scale.
    a, b = np.sort(x, axis=1)[:, :2].T.copy()

    def derivative(scale):
        u, v = np.exp(scale*a), np.exp(scale*b)
        return ((a*u + b*v) / (1 + u + v)).mean() - target

    def objective(scale):
        return float(np.log1p(np.exp(scale*a) + np.exp(scale*b)).mean() - scale*target)

    low, high = 1/BOUNDS[1], 1/BOUNDS[0]
    if not a.any() or derivative(1) == 0:
        scale = 1.0
    elif derivative(low) >= 0:
        scale = low
    elif derivative(high) <= 0:
        scale = high
    else:
        for _ in range(44):
            mid = (low + high) / 2
            if derivative(mid) > 0:
                high = mid
            else:
                low = mid
        scale = (low + high) / 2
    before, after = objective(1), objective(scale)
    if not np.isfinite(after) or after > before + 1e-12:
        raise ValueError("Temperature fit failed its calibration-loss check")
    return {"temperature": 1/scale, "at_bound": 1/scale in BOUNDS,
            "labeled_pixels": len(y), "nll_before": before, "nll_after": after}


def score_pixels(logits, truth, temperature):
    """Return confidence, correctness, NLL, multiclass Brier and dangerous errors."""
    x, y = _inputs(logits, truth)
    if not np.isfinite(temperature) or not BOUNDS[0] <= temperature <= BOUNDS[1]:
        raise ValueError("Temperature outside the frozen range")
    prediction = x.argmax(axis=1)
    scaled = x / temperature
    weights = np.exp(scaled)
    mass = weights.sum(axis=1)
    probabilities = weights / mass[:, None]
    if not np.array_equal(prediction, probabilities.argmax(axis=1)):
        raise ValueError("Temperature changed a predicted class")
    idx = np.arange(len(y)), y
    nll = np.log(mass) - scaled[idx]
    brier = (probabilities**2).sum(axis=1) - 2 * probabilities[idx] + 1
    return 1/mass, prediction == y, nll, brier, (y == 2) & (prediction == 0)


def episode_statistics(scores, episode, n):
    """Keep sufficient statistics for cluster draws without resampling pixels."""
    confidence, correct, nll, brier, missed = scores
    if (episode.dtype.kind not in "iu" or episode.shape != confidence.shape
            or not np.isfinite(confidence).all() or np.any((confidence < 0) | (confidence > 1))
            or np.any((episode < 0) | (episode >= n))):
        raise ValueError("Invalid confidence or episode ID")
    bins = np.minimum((confidence * BINS).astype(np.int64), BINS - 1)
    joint = episode * BINS + bins
    parts = [np.bincount(joint, weights=w, minlength=n*BINS).reshape(n, BINS)
             for w in (None, correct, confidence)]
    high = confidence >= 0.8
    parts.extend(np.bincount(episode, weights=w, minlength=n)[:, None]
                 for w in (nll, brier, high, high & missed))
    return np.concatenate(parts, axis=1)


def endpoints(stats):
    """ECE is the sum of absolute bin gaps, weighted by labeled support."""
    support = stats[..., COUNT].sum(axis=-1)
    if np.any(support <= 0):
        raise ValueError("A score needs positive labeled support")
    gap = np.abs(stats[..., CORRECT] - stats[..., PROB]).sum(axis=-1)
    return {"ece": gap / support, "nll": stats[..., NLL] / support,
            "brier": stats[..., BRIER] / support}


def reliability(stats):
    support = int(stats[COUNT].sum())
    if not support:
        return None
    return {**{k: float(v) for k, v in endpoints(stats).items()},
            "labeled_pixels": support, "correct": int(stats[CORRECT].sum()),
            "confident_pixels": int(stats[CONFIDENT]),
            "confident_contamination_to_sky": int(stats[MISSED]),
            "bins": [{"count": int(total), "correct": int(correct), "confidence_sum": float(conf)}
                     for total, correct, conf in zip(stats[COUNT], stats[CORRECT], stats[PROB], strict=True)]}


def risk_coverage(scores):
    """Sweep whole equal-confidence groups. Risk = errors / retained pixels.

    Area uses a right-endpoint step for every attainable coverage. The compact
    curve records the first attainable coverage at or above each target.
    """
    confidence, correct, _, _, missed = scores
    order = np.argsort(-confidence, kind="stable")
    ranked = confidence[order]
    end = np.flatnonzero(np.r_[ranked[1:] != ranked[:-1], True])
    sizes = end + 1
    risk = np.cumsum(~correct[order])[end] / sizes
    harmful = np.cumsum(missed[order])[end]
    points = []
    for percent in range(5, 101, 5):
        i = np.searchsorted(sizes, (percent * len(order) + 99) // 100)
        points.append({"target_percent": percent, "retained": int(sizes[i]),
                       "coverage": float(sizes[i]/len(order)), "risk": float(risk[i]),
                       "threshold": float(ranked[end[i]]), "contamination_to_sky": int(harmful[i])})
    return {"area": float(np.sum(np.diff(np.r_[0, sizes]) * risk) / len(order)), "points": points}


def paired_change(before, after, *, draws=10000, seed=17):
    """Average model scores, keeping the same episode draws across all seeds.

    Inputs are seed × episode × statistic. Drop episodes with zero support
    in this stratum. No interval can be inferred from a single episode.
    """
    if before.shape != after.shape or before.ndim != 3 or not len(before):
        raise ValueError("Unmatched calibration statistics")
    support = before[..., COUNT].sum(axis=-1)
    if (not np.all(support == support[0]) or
            not np.array_equal(support, after[..., COUNT].sum(axis=-1))):
        raise ValueError("Annotation support changed")
    active = support[0] > 0
    n = int(active.sum())
    if n < 2:
        return None
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1/n), size=draws)
    # Avoid allocating a bootstrap × seed × pixel array.
    deltas = {}
    for a, b in zip(before, after, strict=True):
        left, right = (endpoints(weights @ arm[active]) for arm in (a, b))
        for key in left:
            deltas[key] = deltas.get(key, 0) + (right[key] - left[key]) / len(before)
    return {k: np.quantile(v, [0.025, 0.975]).tolist() for k, v in deltas.items()}
