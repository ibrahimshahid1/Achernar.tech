"""Development-only smooth sky correction for experimental masked local policies.

Work on 4 px blocks. Fourth differences distinguish sharp edges from a
slowly varying sky. Keep those edges and their surroundings out of the
ridge test and protect them when interpolating the residual sky.
"""

from dataclasses import dataclass
from functools import lru_cache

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
MAX_GAP = BLOCK * PROTECT_BLOCKS
GAP_REACH = PROTECT_BLOCKS + TAPER_BLOCKS
# Median absolute value of the 2x2 diagonal difference of independent
# unit Gaussian samples, with coefficients [1,-1,-1,1].
DIAGONAL_MAD = 1.3489795003921634


def config(*, curvature=False, bridge_gaps=False, protect_points=False, use_profiles=False, recheck=False):
    settings = {"rule": "smooth_residual_v3", "patch_blocks": PATCH_BLOCKS,
            "min_coherence": MIN_COHERENCE, "min_patches": MIN_PATCHES, "block_px": BLOCK, "edge_sigma": EDGE_SIGMA,
            "step_sigma": STEP_SIGMA, "protect_blocks": PROTECT_BLOCKS, "taper_blocks": TAPER_BLOCKS,
            "residual_sigma": RESIDUAL_SIGMA}
    if curvature:
        settings["rule"] = "curvature_residual_v2"
        settings["curvature"] = {
            "energy_floor_sigma": ENERGY_FLOOR_SIGMA, "local_taper_blocks": TAPER_BLOCKS,
            "tensor_radius_blocks": TENSOR_RADIUS, "min_coherence": CURVATURE_COHERENCE,
            "continuation_blocks": CONTINUATION_BLOCKS, "kernel": list(KERNEL),
            "center_min_fraction": 0.5, "axis_min_fraction": 0.25,
        }
    if bridge_gaps:
        settings["rule"] = "curvature_residual_v3"
        settings["gap_interpolation"] = {
            "rule": "bracketed_hermite_v1", "max_missing_samples": MAX_GAP,
            "reach_blocks": GAP_REACH, "weight_power": 6,
        }
    if protect_points:
        settings["rule"] = "curvature_residual_v4"
        settings["compact_protection"] = {
            "rule": "biaxial_fourth_difference_v1", "threshold_sigma": POINT_SIGMA,
            "step_px": POINT_STEP, "peak_radius_px": POINT_STEP, "footprint_radius_px": POINT_RADIUS,
        }
    if use_profiles:
        settings["rule"] = "curvature_residual_v5"
        settings["profile"] = {
            "rule": "isolated_moffat_fourth_projection_v1",
            "beta": PROFILE_BETA, "fwhm_px": list(PROFILE_WIDTHS), "offsets_px": list(PROFILE_OFFSETS),
            "radius_px": PROFILE_RADIUS, "min_projection": MIN_PROJECTION,
        }
    if recheck:
        settings["rule"] = "curvature_residual_v6"
        settings["recheck"] = {
            "rule": "observed_strong_profiles_preserve_edges_v1",
            "weak_sigma": WEAK_SIGMA, "weak_projection_above": WEAK_PROJECTION,
        }
    return settings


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


TENSOR_RADIUS = 6
ENERGY_FLOOR_SIGMA = 2
CURVATURE_COHERENCE = 0.8
CONTINUATION_BLOCKS = 8
KERNEL = (-3, 12, 17, 12, -3)


def _continuation(means, sigma):
    """Test for aligned curvature gradients, including across a junction.

    Center energy keeps distant edges from voting for nearby stellar rims.
    Both the existing 16 px flanks and 48 px gradient checks still apply.
    """
    a = np.pad(means, 1, mode="edge")
    laplace = ((a[2:, 1:-1] - 2 * means + a[:-2, 1:-1])
               + (a[1:-1, 2:] - 2 * means + a[1:-1, :-2]))
    gy, gx = np.gradient(laplace)
    invalid = ~(np.isfinite(gy) & np.isfinite(gx) & np.isfinite(laplace))
    gy[invalid] = gx[invalid] = 0

    def total(z, radius=TENSOR_RADIUS):
        # Integral image over a square neighbourhood. Missing stencils
        # cast no vote. Keep the same denominator at the frame edges.
        size = 2 * radius + 1
        summed = np.pad(z, radius).cumsum(axis=1).cumsum(axis=0)
        summed = np.pad(summed, ((1, 0), (1, 0)))
        return (summed[size:, size:] - summed[:-size, size:]
                - summed[size:, :-size] + summed[:-size, :-size])

    xx, yy, xy = total(gx * gx), total(gy * gy), total(gx * gy)
    energy = xx + yy
    center = total(gx * gx, 1) + total(gy * gy, 1)
    area = (2 * TENSOR_RADIUS + 1)**2
    # Reject noise-only directions and cancellation in flat windows.
    strong = (energy > area * (ENERGY_FLOOR_SIGMA * sigma)**2) & (2 * center * area >= 9 * energy)
    aligned = (xx - yy)**2 + 4 * xy**2 >= (CURVATURE_COHERENCE * energy)**2
    supported = strong & aligned & np.isfinite(laplace)
    local = np.zeros_like(means)
    if not any(4 * axis.sum() >= axis.size for axis in (supported.any(0), supported.any(1))):
        return local
    for radius in range(1, CONTINUATION_BLOCKS + 1):
        supported = _dilate(supported)
        if radius + TAPER_BLOCKS > CONTINUATION_BLOCKS:
            local += supported
    return local / TAPER_BLOCKS


@dataclass
class Curvature:
    data: np.ndarray
    coarse: Continuum
    local: np.ndarray
    stencil_mask: np.ndarray | None = None

    def apply(self, level):
        """Blend a local five-sample quadratic fit with the smooth block model."""
        base = level.copy()
        self.coarse.apply(base)
        # Retain complete horizontal fits before writing the level. NaNs
        # invalidate fits touching any unsupported stencil samples.
        missing = self.coarse.excluded if self.stencil_mask is None else self.stencil_mask
        h, w = level.shape
        horizontal = np.empty((h, w), dtype=np.float64)
        for start in range(0, h, 128):
            strip = slice(start, start + 128)
            residual = self.data[strip].astype(np.float64) - level[strip]
            residual[missing[strip]] = np.nan
            extended = np.pad(residual, ((0, 0), (2, 2)), mode="edge")
            horizontal[strip] = sum(c * extended[:, k:k+w] for k, c in enumerate(KERNEL)) / 35

        scale = RESIDUAL_SIGMA * self.coarse.sigma
        xi = np.minimum(np.arange(w) // BLOCK, self.local.shape[1] - 1)
        yi = np.minimum(np.arange(h) // BLOCK, self.local.shape[0] - 1)
        changed = 0
        for start in range(0, h, 128):
            strip = slice(start, start + 128)
            y = np.arange(start, min(start + 128, h))
            sky = sum(c * horizontal[np.clip(y + k - 2, 0, h - 1)] for k, c in enumerate(KERNEL)) / 35
            sky[~np.isfinite(sky)] = 0
            alpha = self.local[yi[strip, None], xi]
            weight = self.coarse.weights[yi[strip, None], xi]
            correction = sky * np.clip(np.abs(sky) / scale - 1, 0, 1) * weight
            correction[self.coarse.excluded[strip]] = 0
            fine = (level[strip] + correction).astype(np.float32)
            updated = (base[strip] + alpha * (fine.astype(np.float64) - base[strip])).astype(np.float32)
            changed += int(np.count_nonzero(updated != level[strip]))
            level[strip] = updated
        return changed


def _gap_estimates(data, excluded, y, x):
    """Interpolate short gaps along observed chords, never from other estimates."""
    h, w = data.shape
    total = np.zeros(y.size)
    norm = np.zeros(y.size)

    def anchor(dy, dx):
        distance = np.zeros(y.size, dtype=int)
        values = np.full(y.size, np.nan)
        outer = np.full(y.size, np.nan)
        for step in range(1, MAX_GAP + 2):
            row, col = y + dy * step, x + dx * step
            inside = (row >= 0) & (col >= 0) & (row < h) & (col < w)
            ok = inside & ~excluded[row.clip(0, h - 1), col.clip(0, w - 1)]
            if step > 1:
                slope = ok & (distance == step - 1)
                outer[slope] = data[row[slope], col[slope]]
                if distance.all():
                    break
            hit = ok & (distance == 0)
            distance[hit] = step
            values[hit] = data[row[hit], col[hit]]
        return distance, values, outer

    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        left, a, before = anchor(-dy, -dx)
        right, b, after = anchor(dy, dx)
        span = np.maximum(1, left + right)
        ok = (left > 0) & (right > 0) & (span <= MAX_GAP + 1)
        t = left / span
        value = a + (b - a) * t
        # Cubic Hermite with one-sided slopes. Use the secant alone
        # when either endpoint lacks an adjacent outer observation.
        slope = (b - a) / span
        term = t * (1 - t) * span * ((1 - t) * (a - before - slope) + t * (slope - after + b))
        value += np.where(np.isfinite(term), term, 0)
        length2 = span * span * (dx * dx + dy * dy)
        weight = 1 / (length2 * length2 * length2)
        total[ok] += value[ok] * weight[ok]
        norm[ok] += weight[ok]
    valid = norm > 0
    return y[valid], x[valid], total[valid] / norm[valid]


POINT_STEP = 2
POINT_RADIUS = 2 * POINT_STEP
POINT_SIGMA = 5


def _point_mask(data, excluded, sigma, peaks=None):
    """Find peaks with sharp positive fourth differences on both axes."""
    radius, step = POINT_RADIUS, POINT_STEP
    h, w = data.shape
    limit = POINT_SIGMA * np.sqrt(70) * sigma
    footprint = None
    for start in range(radius, h - radius, 128):
        stop = min(start + 128, h - radius)
        # Include the neighbours needed to break ties across strips.
        lo, hi = max(radius, start - step), min(h - radius, stop + step)
        rows = slice(lo - radius, hi + radius)
        samples = data[rows].astype(np.float64)
        samples[excluded[rows]] = np.nan

        def fourth(dy, dx):
            def at(k):
                y, x = radius + k * dy, radius + k * dx
                return samples[y:y+hi-lo, x:x+w-2*radius]

            return 6 * at(0) - 4 * (at(-1) + at(1)) + at(-2) + at(2)

        dx, dy = fourth(0, step), fourth(step, 0)
        score = np.where((dx > limit) & (dy > limit), dx + dy, 0)
        for j, i in zip(*np.nonzero(score[start-lo:stop-lo])):
            row = j + start - lo
            neighbours = score[max(0, row-step):row+step+1, max(0, i-step):i+step+1]
            if score[row, i] < neighbours.max():
                continue
            if footprint is None:
                footprint = np.zeros_like(excluded)
                y, x = np.mgrid[-radius:radius+1, -radius:radius+1]
                disk = x*x + y*y <= radius*radius
            if peaks is not None:
                peaks[start + j, i + radius] = True
            top = start + j - radius
            footprint[top:top+2*radius+1, i:i+2*radius+1] |= disk
    return footprint


PROFILE_RADIUS = 9
PROFILE_BETA = 3.5
PROFILE_WIDTHS = (2., 2.5, 3., 3.5, 4., 4.5, 5.)
PROFILE_OFFSETS = (-0.5, 0., 0.5)
MIN_PROJECTION = 0.5


def _profile_response(patch):
    """Summed fourth differences reject a locally cubic sky."""
    c = patch[..., 4:-4, 4:-4]
    dx = (6*c - 4*(patch[..., 4:-4, 2:-6] + patch[..., 4:-4, 6:-2])
          + patch[..., 4:-4, :-8] + patch[..., 4:-4, 8:])
    dy = (6*c - 4*(patch[..., 2:-6, 4:-4] + patch[..., 6:-2, 4:-4])
          + patch[..., :-8, 4:-4] + patch[..., 8:, 4:-4])
    return dx + dy


@lru_cache(maxsize=1)
def _profiles():
    """Match the Rust order of vertical offset, width, horizontal offset."""
    r = PROFILE_RADIUS
    y, x = np.mgrid[-r:r+1, -r:r+1]
    dy, width, dx = np.meshgrid(PROFILE_OFFSETS, PROFILE_WIDTHS, PROFILE_OFFSETS, indexing="ij")
    distance2 = (x - dx.reshape(-1, 1, 1))**2 + (y - dy.reshape(-1, 1, 1))**2
    scale = 0.25 * width.reshape(-1, 1, 1)**2 / (2**(1 / PROFILE_BETA) - 1)
    values = (1 + distance2 / scale)**(-PROFILE_BETA)
    kernels = _profile_response(values).reshape(len(values), -1)
    norms = np.linalg.norm(kernels, axis=1)
    return values, kernels / norms[:, None], norms


WEAK_SIGMA = 3
WEAK_PROJECTION = 0.65


def _profile_model(patch, weak=False):
    observed = _profile_response(patch).ravel()
    values, kernels, norms = _profiles()
    scores = kernels @ observed
    best = np.argmax(scores)
    score = scores[best]
    energy = observed @ observed
    if score <= 0 or score**2 < MIN_PROJECTION**2 * energy:
        return None
    if weak and score**2 <= WEAK_PROJECTION**2 * energy:
        return None
    return (score / norms[best]) * values[best]


def _peak_neighbours(peaks, y, x):
    d = 2 * PROFILE_RADIUS
    return peaks[max(0, y-d):y+d+1, max(0, x-d):x+d+1]


def _add_weak_peaks(original, excluded, sigma, peaks, points):
    """Keep only isolated, fully observed and well-supported proposals."""
    proposed = np.zeros_like(excluded)
    _point_mask(original, excluded, sigma * WEAK_SIGMA / POINT_SIGMA, proposed)
    r = PROFILE_RADIUS
    h, w = original.shape
    for y, x in zip(*np.nonzero(proposed)):
        if (y < r or x < r or y+r >= h or x+r >= w or _peak_neighbours(peaks, y, x).any()):
            proposed[y, x] = False
            continue
        window = np.s_[y-r:y+r+1, x-r:x+r+1]
        if excluded[window].any() or _profile_model(original[window].astype(np.float64), weak=True) is None:
            proposed[y, x] = False
    # Evaluate disjointness against the entire passing set, before
    # adding any disks, to reject overlapping weak peaks symmetrically.
    radius = POINT_RADIUS
    yy, xx = np.mgrid[-radius:radius+1, -radius:radius+1]
    disk = xx*xx + yy*yy <= radius*radius
    for y, x in zip(*np.nonzero(proposed)):
        if np.count_nonzero(_peak_neighbours(proposed, y, x)) != 1:
            continue
        if points is None:
            points = np.zeros_like(excluded)
        points[y-radius:y+radius+1, x-radius:x+radius+1] |= disk
        peaks[y, x] = True
    return points


def _fit_profiles(original, excluded, peaks, local, plane, strong=None):
    """Replace only isolated, fully supported disks with a fitted profile."""
    near = _gap_support(local)
    r = PROFILE_RADIUS
    h, w = original.shape
    fitted = None
    for y, x in zip(*np.nonzero(peaks)):
        if y < r or x < r or y+r >= h or x+r >= w or not near[y // BLOCK, x // BLOCK]:
            continue
        window = np.s_[y-r:y+r+1, x-r:x+r+1]
        if np.count_nonzero(_peak_neighbours(peaks, y, x)) != 1 or excluded[window].any():
            continue
        patch = original[window].astype(np.float64)
        weak = strong is not None and not strong[y, x]
        model = _profile_model(patch, weak)
        if model is not None:
            plane[window] = patch - model
            if strong is not None and not weak:
                if fitted is None:
                    fitted = np.zeros_like(excluded)
                fitted[window] = True
    return fitted


def _recheck_support(original, valid, data, fitted, local, sigma):
    """Only accepted strong profiles may affect continuation evidence."""
    observed = np.full(valid.shape, np.nan)
    for row in range(0, valid.shape[0], 32):
        strip = slice(row * BLOCK, (row + 32) * BLOCK)
        samples = np.where(fitted[strip], data[strip], original[strip])
        use = valid[row:row+32]
        blocks = _blocks(samples).transpose(0, 2, 1, 3)
        observed[row:row+32][use] = blocks[use].mean(axis=(1, 2), dtype=np.float64)
    revised = _continuation(observed, sigma)
    revised[~_gap_support(local)] = 0
    return np.maximum(local, revised)


def _gap_support(local):
    near = local > 0
    for _ in range(GAP_REACH):
        near = _dilate(near)
    return near


def _gap_samples(data, excluded, local, targets):
    """Provide stencil samples only near an independently selected ridge."""
    near = _gap_support(local)
    for start in range(0, data.shape[0], 128):
        y, x = np.nonzero(targets[start:start + 128])
        y += start
        use = near[np.minimum(y // BLOCK, near.shape[0] - 1), np.minimum(x // BLOCK, near.shape[1] - 1)]
        if not use.any():
            continue
        y, x, values = _gap_estimates(data, excluded, y[use], x[use])
        if y.size:
            yield y, x, values


def _protection(means, valid, sigma, local):
    # Fourth difference coefficients [1,-4,6,-4,1] have squared norm 70.
    limit = EDGE_SIGMA * np.sqrt(70) * sigma / BLOCK
    protected = ~valid
    protected[:, 2:-2] |= np.abs(np.diff(means, 4, axis=1)) > limit
    protected[2:-2] |= np.abs(np.diff(means, 4, axis=0)) > limit
    if local is not None:
        protected &= ~valid | (local == 0)
    return _dilate(_dilate(protected))


def prepare(data, excluded, *, curvature=False, bridge_gaps=False, protect_points=False, use_profiles=False, recheck=False):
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
    local = _continuation(means, sigma) if curvature else None
    protected = _protection(means, valid, sigma, local)
    if not _spans(means, protected, sigma) or not _coherent(means, protected, sigma):
        return None
    # No estimated sample may contribute to activation, noise, or the
    # curvature tensor. Retain the detector mask on the exported level.
    missing = None
    original = data
    if bridge_gaps and local is not None and local.any():
        if excluded.any():
            for y, x, values in _gap_samples(original, excluded, local, excluded):
                if missing is None:
                    data, missing = original.copy(), excluded.copy()
                data[y, x] = values
                missing[y, x] = False
            if missing is not None:
                supported = ~_blocks(missing).any(axis=(1, 3))
                new = supported & ~valid
                means[new] = _blocks(data).transpose(0, 2, 1, 3)[new].mean(axis=(1, 2), dtype=np.float64)
                protected = _protection(means, supported, sigma, local)
        if protect_points:
            # Each compact source borrows sky only from observed samples
            # outside every peak disk. Keep the prior support and taper.
            peaks = np.zeros_like(excluded) if use_profiles else None
            points = _point_mask(original, excluded, sigma, peaks)
            strong = peaks.copy() if recheck and use_profiles else None
            if strong is not None:
                points = _add_weak_peaks(original, excluded, sigma, peaks, points)
            if points is not None:
                for y, x, values in _gap_samples(original, excluded | points, local, points):
                    if data is original:
                        data = original.copy()
                    data[y, x] = values
                if use_profiles and data is not original:
                    fitted = _fit_profiles(original, excluded, peaks, local, data, strong)
                    if fitted is not None:
                        revised = _recheck_support(original, valid, data, fitted, local, sigma)
                        if np.any(revised > local):
                            local = revised
                            # Reapply the original edge evidence before
                            # any compact disks or profile corrections.
                            protected = _protection(means, np.isfinite(means), sigma, local)
                supported = np.isfinite(means)
                means[supported] = _blocks(data).transpose(0, 2, 1, 3)[supported].mean(axis=(1, 2), dtype=np.float64)
    weights = np.zeros_like(means)
    for radius in range(3, PROTECT_BLOCKS + TAPER_BLOCKS):
        protected = _dilate(protected)
        if radius >= PROTECT_BLOCKS:
            weights += ~protected
    coarse = Continuum(means, weights / TAPER_BLOCKS, sigma, excluded)
    if local is not None and local.any():
        return Curvature(data, coarse, local, missing)
    return coarse
