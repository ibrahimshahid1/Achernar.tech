"""Train a bounded, scores-only cloud adjustment on out-of-episode RGB predictions."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from ml.coc import IGNORE_INDEX

MAX_SHIFT = 0.5
L2 = 0.01
RANGE_QUANTILES = (0.05, 0.5, 0.95)


def score_margins(logits):
    """Compute two relative scores without feeding the RGB image to the head."""
    logits = np.asarray(logits)
    if logits.ndim < 2 or logits.shape[-1] != 3 or not np.isfinite(logits).all():
        raise ValueError("Expected finite clear, cloudy and obstructed logits")
    clear, cloud, blocked = np.moveaxis(logits.astype(np.float64), -1, 0)
    return np.stack((cloud - clear, np.maximum(clear, cloud) - blocked), axis=-1)


def training_pixels(logits, truth, select):
    """Fit only where a training label and the RGB model both indicate visible sky."""
    margins = score_margins(logits)
    if (truth.shape != margins.shape[:-1] or select.shape != truth.shape or select.dtype != bool
            or not np.isin(truth, [0, 1, 2, IGNORE_INDEX]).all()):
        raise ValueError("Invalid training pixel selection")
    keep = select & (truth < 2) & (margins[..., 1] >= 0)
    return margins[keep], truth[keep]


def basis(margins, limits):
    low, center, high = np.asarray(limits)
    span = np.maximum(high - low, 0.001)
    distance = np.maximum(low - margins, margins - high) / span
    t = 1 - np.clip(distance, 0, 1)
    support = np.prod(t * t * (3 - 2 * t), axis=-1)
    terms = np.tanh((margins - center) / span)
    return support[..., None] * np.concatenate((np.ones_like(support)[..., None], terms), axis=-1)


@dataclass(frozen=True)
class Correction:
    limits: tuple
    coefficients: tuple

    def __post_init__(self):
        limits, coefficients = np.asarray(self.limits), np.asarray(self.coefficients)
        if (limits.shape != (3, 2) or not np.isfinite(limits).all()
                or (np.diff(limits, axis=0) < 0).any() or coefficients.shape != (3,)
                or not np.isfinite(coefficients).all() or (abs(coefficients) > MAX_SHIFT / 3).any()):
            raise ValueError("Invalid bounded correction")

    def predict(self, logits):
        """Return RGB labels, adjusted labels and a per-pixel log-odds change."""
        margins = score_margins(logits)
        before = np.asarray(logits).argmax(axis=-1)
        shift = basis(margins, self.limits) @ np.asarray(self.coefficients)
        shift = np.where(before == 2, 0, shift)
        after = np.where(before == 2, 2, (margins[..., 0] + shift) > 0)
        return before, after, shift


def _weighted_limits(margins, weights):
    limits = []
    for column in margins.T:
        order = np.argsort(column, kind="stable")
        cdf = np.cumsum(weights[order])
        limits.append(column[order[np.searchsorted(cdf, RANGE_QUANTILES)]])
    return np.column_stack(limits)


def fit(samples):
    """Use equal episode weight, shared across eligible images, then pixels."""
    eligible = [(group, scores, truth) for group, scores, truth in samples if len(truth)]
    groups = Counter(group for group, _, _ in eligible)
    if not groups:
        raise ValueError("No eligible fitting pixels")
    margins = np.concatenate([scores for _, scores, _ in eligible])
    y = np.concatenate([truth for _, _, truth in eligible]).astype(float)
    if (margins.shape != (len(y), 2) or not np.isfinite(margins).all()
            or (margins[:, 1] < 0).any() or np.unique(y).tolist() != [0, 1]):
        raise ValueError("Expected labeled visible fitting pixels for both sky classes")
    weights = np.concatenate([
        np.full(len(truth), 1 / (len(groups) * groups[group] * len(truth)))
        for group, _, truth in eligible
    ])
    limits = _weighted_limits(margins, weights)
    design = basis(margins, limits)
    fixed = margins[:, 0]

    def objective(beta):
        z = fixed + design @ beta
        mean_ce = weights @ np.logaddexp(0, np.where(y == 1, -z, z))
        grad = design.T @ (weights * (expit(z) - y)) + L2 * beta
        return float(mean_ce + 0.5 * L2 * (beta @ beta)), grad

    zero = np.zeros(3)
    bound = MAX_SHIFT / len(zero)
    result = minimize(objective, zero, jac=True, method="L-BFGS-B",
                      bounds=[(-bound, bound)] * len(zero))
    if not result.success or not np.isfinite(result.fun):
        raise ValueError(f"Correction fit failed: {result.message}")
    head = Correction(tuple(map(tuple, limits.tolist())), tuple(result.x.tolist()))
    receipt = dict(episodes=len(groups), eligible_images=len(eligible),
                   images=len(samples), clear=int((y == 0).sum()), cloudy=int((y == 1).sum()),
                   initial_objective=objective(zero)[0], objective=float(result.fun),
                   iterations=int(result.nit), episode_weights="equal_across_eligible_episodes")
    return head, receipt
