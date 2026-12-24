"""Development-only smooth sky correction for masked_local_v2_3.

Work on 4 px blocks. Fourth differences distinguish sharp edges from a
slowly varying sky. Keep those edges and their surroundings out of the
ridge test and protect them when interpolating the residual sky.
"""

from dataclasses import dataclass

import numpy as np


BLOCK = 4
EDGE_SIGMA = 8
STEP_SIGMA = 4
PATCH_BLOCKS = 12
MIN_COHERENCE = 0.9
MIN_PATCHES = 3
PROTECT_BLOCKS = 3
TAPER_BLOCKS = 3
RESIDUAL_SIGMA = 2
# Median absolute value of the 2x2 diagonal difference of independent
# unit Gaussian samples, with coefficients [1,-1,-1,1].
DIAGONAL_MAD = 1.3489795003921634


def config():
    return {"rule": "smooth_residual_v3", "patch_blocks": PATCH_BLOCKS,
            "min_coherence": MIN_COHERENCE, "min_patches": MIN_PATCHES, "block_px": BLOCK, "edge_sigma": EDGE_SIGMA,
            "step_sigma": STEP_SIGMA, "protect_blocks": PROTECT_BLOCKS, "taper_blocks": TAPER_BLOCKS,
            "residual_sigma": RESIDUAL_SIGMA}


def _blocks(data):
    ny, nx = np.array(data.shape) // BLOCK
    return data[:ny * BLOCK, :nx * BLOCK].reshape(ny, BLOCK, nx, BLOCK)


def _dilate(mask):
    # One Chebyshev step using separable three-sample maxima.
    rows = mask.copy()
    rows[1:] |= mask[:-1]
    rows[:-1] |= mask[1:]
    result = rows.copy()
    result[:, 1:] |= rows[:, :-1]
    result[:, :-1] |= rows[:, 1:]
    return result


def _spans(means, protected, sigma):
    # A 16 px cell needs four usable 4 px samples outside the edge halo.
    samples = _blocks(np.where(protected, np.inf, means))
    ny, _, nx, _ = samples.shape
    samples = np.sort(samples.transpose(0, 2, 1, 3).reshape(ny, nx, -1), axis=-1)
    count = np.isfinite(samples).sum(axis=2)
    levels = np.take_along_axis(samples, (count // 2)[..., None], axis=2)[..., 0]
    levels[count < 4] = np.nan
    # A gap in detector support breaks a profile. A sharp stellar edge
    # excluded by the structure test is allowed to interrupt the sky.
    gaps = _blocks(np.isfinite(means)).sum(axis=(1, 3)) < 4
    for lines, missing in ((levels, gaps), (levels.T, gaps.T)):
        # Both differences require adjacent supported cells. A masked
        # cell can never become the low side of a step.
        delta = np.diff(lines, axis=1)
        steps = np.arange(1, lines.shape[1])
        rise = np.maximum.accumulate(np.where(delta > STEP_SIGMA * sigma, steps, 0), axis=1)
        gap = np.maximum.accumulate(np.where(missing[:, 1:], steps, 0), axis=1)
        peaks = np.any((rise > gap) & (delta < -STEP_SIGMA * sigma), axis=1)
        if int(peaks.sum()) >= max(3, len(lines) // 2 + 1):
            return True
    return False


def _coherent(means, protected, sigma):
    """Require aligned gradients over several disjoint 48 px patches.

    Smooth, wide stellar profiles can have two strong flanks as well.
    Their gradients rotate within a patch, unlike an extended ridge.
    """
    gy, gx = np.gradient(means)
    invalid = ~(np.isfinite(gy) & np.isfinite(gx) & np.isfinite(means))
    gy[invalid] = gx[invalid] = 0
    n = PATCH_BLOCKS
    ny, nx = np.array(means.shape) // n

    def patch_sum(values):
        return values[:ny * n, :nx * n].reshape(ny, n, nx, n).sum(axis=(1, 3))

    # Eigenvalue contrast of the second-moment matrix of the gradients.
    # Sharp edges can reduce coherence but cannot supply the steep votes.
    xx, yy, xy = patch_sum(gx * gx), patch_sum(gy * gy), patch_sum(gx * gy)
    aligned = (xx - yy)**2 + 4 * xy**2 > (MIN_COHERENCE * (xx + yy))**2
    steep = patch_sum((gx * gx + gy * gy > sigma * sigma) & ~protected)
    return np.count_nonzero(aligned & (8 * steep >= n * n)) >= MIN_PATCHES


@dataclass
class Continuum:
    means: np.ndarray
    weights: np.ndarray
    sigma: float
    excluded: np.ndarray

    def apply(self, level):
        """Add only a significant, smooth residual to the SEP level in place."""
        residual = self.means - _blocks(level).mean(axis=(1, 3), dtype=np.float64)
        # Invalid blocks and their interpolation neighbours have zero
        # weight. Never let their values enter arithmetic as NaN.
        residual[~np.isfinite(residual)] = 0.0
        h, w = level.shape

        def axis(n, nodes):
            t = (np.arange(n) - (BLOCK - 1) / 2) / BLOCK
            i = np.clip(np.floor(t).astype(int), 0, nodes - 2)
            return i, t - i

        # Bilinear interpolation with linear extrapolation over partial
        # border blocks. Evaluate in strips to bound the temporary arrays.
        x, u = axis(w, residual.shape[1])
        y, v = axis(h, residual.shape[0])
        xi = np.minimum(np.arange(w) // BLOCK, residual.shape[1] - 1)
        yi = np.minimum(np.arange(h) // BLOCK, residual.shape[0] - 1)
        scale = RESIDUAL_SIGMA * self.sigma
        changed = 0
        for start in range(0, h, 128):
            strip = slice(start, start + 128)
            j = y[strip, None]
            t = v[strip, None]
            top = (1 - u) * residual[j, x] + u * residual[j, x + 1]
            bottom = (1 - u) * residual[j + 1, x] + u * residual[j + 1, x + 1]
            sky = (1 - t) * top + t * bottom
            correction = sky * np.clip(np.abs(sky) / scale - 1, 0, 1) * self.weights[yi[strip, None], xi]
            # The trailing partial row/column can have a detector mask
            # even when its nearest complete interpolation block is valid.
            correction[self.excluded[strip]] = 0
            updated = (level[strip] + correction).astype(np.float32)
            changed += int(np.count_nonzero(updated != level[strip]))
            level[strip] = updated
        return changed


def prepare(data, excluded):
    """Return no correction without supported structure on both flanks."""
    if min(data.shape) < 3 * BLOCK * BLOCK:
        return None
    valid = ~_blocks(excluded).any(axis=(1, 3))
    if valid.sum() * 2 < valid.size:
        return None
    # The mixed difference cancels constant and locally linear gradients.
    samples = _blocks(data).transpose(0, 2, 1, 3)[valid]
    d = samples[:, ::2, ::2].astype(np.float64) + samples[:, 1::2, 1::2]
    d -= samples[:, 1::2, ::2]
    d -= samples[:, ::2, 1::2]
    sigma = float(np.median(np.abs(d))) / DIAGONAL_MAD
    if not np.isfinite(sigma) or sigma <= 0:
        return None
    means = np.full(valid.shape, np.nan)
    means[valid] = samples.mean(axis=(1, 2), dtype=np.float64)
    # Fourth difference coefficients [1,-4,6,-4,1] have squared norm 70.
    limit = EDGE_SIGMA * np.sqrt(70) * sigma / BLOCK
    protected = ~valid
    protected[:, 2:-2] |= np.abs(np.diff(means, 4, axis=1)) > limit
    protected[2:-2] |= np.abs(np.diff(means, 4, axis=0)) > limit
    protected = _dilate(_dilate(protected))
    if not _spans(means, protected, sigma) or not _coherent(means, protected, sigma):
        return None
    weights = np.zeros_like(means)
    for radius in range(3, PROTECT_BLOCKS + TAPER_BLOCKS):
        protected = _dilate(protected)
        if radius >= PROTECT_BLOCKS:
            weights += ~protected
    return Continuum(means, weights / TAPER_BLOCKS, sigma, excluded)
