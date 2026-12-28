"""Offline background levels supported by independent dark exposures.

Dark masters supply only the shape of a detector-fixed component. Fit its
amplitude and a bounded registration using observed science pixels. Leave
the detector mask and the extraction noise with their original estimator.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy import ndimage

from . import smooth_sky


TILE = 4
SMOOTH_PIXELS = 2.0
MAX_SHIFT_PIXELS = 24.0
AMPLITUDE_BOUNDS = (0.45, 1.80)


@dataclass(frozen=True)
class DarkPattern:
    level: np.ndarray
    supported: np.ndarray
    disagreement: float
    scale: float


def dark_pattern(first, second, excluded):
    """Estimate a smooth fixed pattern from two disjoint groups of darks."""
    a, b, bad = np.asarray(first), np.asarray(second), np.asarray(excluded)
    if a.ndim != 2 or a.shape != b.shape or a.shape != bad.shape or bad.dtype != np.bool_:
        raise ValueError("Expected two dark masters with matching Boolean exclusions")
    if a.size == 0:
        return None
    usable = ~bad & np.isfinite(a) & np.isfinite(b)
    if usable.mean() < 0.85:
        return None
    coverage = ndimage.gaussian_filter(usable.astype(float), SMOOTH_PIXELS)
    supported = coverage >= 0.55
    comparison = coverage >= 0.90
    if not comparison.any():
        return None

    def smooth(master):
        level = ndimage.gaussian_filter(np.where(usable, master, 0.0).astype(float), SMOOTH_PIXELS)
        np.divide(level, coverage, where=supported, out=level)
        level -= np.median(level[comparison])
        level[~supported] = 0.0
        return level

    a, b = smooth(a), smooth(b)
    level = (a + b) / 2.0
    disagreement = float(np.sqrt(np.mean((a[comparison] - b[comparison]) ** 2)))
    scale = float(np.std(level[comparison]))
    if scale < max(0.5, 5 * disagreement):
        return None
    return DarkPattern(level, supported, disagreement, scale)


def _tiles(image, bad):
    h, w = image.shape
    rows, cols = h // TILE, w // TILE

    def blocks(a):
        return a[:rows*TILE, :cols*TILE].reshape(rows, TILE, cols, TILE).transpose(0, 2, 1, 3)

    usable = ~blocks(bad).any(axis=(2, 3))
    row, col = np.nonzero(usable)
    if usable.mean() < 0.60:
        return None
    pixels = blocks(image)[usable].astype(float)
    mixed = (pixels[:, ::2, ::2] - pixels[:, ::2, 1::2] - pixels[:, 1::2, ::2] + pixels[:, 1::2, 1::2]) / 2
    noise = float(np.median(np.abs(mixed)) / 0.67449)
    if not np.isfinite(noise) or noise <= 0:
        return None
    x, y = (col + 0.5) * TILE - 0.5, (row + 0.5) * TILE - 0.5
    design = np.column_stack([np.ones_like(x), 2 * x / (w - 1) - 1, 2 * y / (h - 1) - 1])
    sector = (row * 4 // rows) * 4 + col * 4 // cols
    return x, y, row, col, design, sector, usable, np.median(pixels, axis=(1, 2)), noise


def _coverage(sector, inliers, tile_count):
    return np.bincount(sector[inliers], minlength=16) / (tile_count / 16)


def _verified_fit(design, values, scatter, sector, row, col, usable):
    """Verify the fit on interleaved spatial samples from the observation."""
    fit = smooth_sky._fit(design, values, scatter)
    if fit is None:
        return None
    # Trim bright source neighborhoods, where median tiles can still include
    # source wings. The refinement must leave sky samples across the detector.
    bright = np.zeros(usable.shape, dtype=bool)
    bright[row, col] = fit[1] > 4.5
    clean = None
    for width in (3, 2, 1):
        free = ~ndimage.binary_dilation(bright, iterations=width)[row, col]
        if free.mean() >= 0.25 and _coverage(sector, free, usable.size).min() >= 0.16:
            clean = free
            break
    if clean is None:
        return None
    fit = smooth_sky._fit(design[clean], values[clean], scatter)
    if fit is None:
        return None
    coeff, errors, weights = fit
    valid = _coverage(sector[clean], weights > 0.5, usable.size)
    if valid.min() < 0.13 or (errors < -3).mean() > 0.012:
        return None
    # Scores from held-out tiles detect large local residuals and unstable
    # background fits even when the global fit spans a large sky fraction.
    active = np.flatnonzero(clean)
    parity = (row[active] + col[active]) % 2
    worst = 0.0
    for fold in (0, 1):
        train, check = active[parity != fold], active[parity == fold]
        if min(len(train), len(check)) < 16:
            return None
        half_fit = smooth_sky._fit(design[train], values[train], scatter)
        if half_fit is None:
            return None
        residual = (values[check] - design[check] @ half_fit[0]) / scatter
        worst = max(worst, float(np.max(np.abs(design[check] @ (half_fit[0] - coeff) / scatter))))
        if (residual < -3).mean() > 0.017:
            return None
        for k in range(16):
            region = residual[sector[check] == k]
            if region.size < 8 or abs(np.median(region)) > 0.65:
                return None
    if worst > 0.75:
        return None
    return coeff, dict(tile_support=float(clean.mean()), min_region=float(valid.min()), split_delta=worst,
                       wing_clearance_px=width * TILE)


def _sample(array, y, x):
    return ndimage.map_coordinates(array, [y, x], order=1, mode="nearest", prefilter=False)


def _registered(pattern, x, y, plane, values, scatter):
    dx, dy = 0.0, 0.0
    gy, gx = np.gradient(pattern.level)
    for _ in range(5):
        coords = y - dy, x - dx
        design = np.column_stack([plane, _sample(pattern.level, *coords) / pattern.scale,
                                  8 * _sample(gx, *coords) / pattern.scale, 8 * _sample(gy, *coords) / pattern.scale])
        fit = smooth_sky._fit(design, values, scatter)
        if fit is None or not (0.25 <= fit[0][3] / pattern.scale <= 2.30):
            return None
        step = np.clip(-8 * fit[0][4:6] / fit[0][3], -12.0, 12.0)
        dx, dy = np.array([dx, dy]) + step
        if max(abs(dx), abs(dy)) > MAX_SHIFT_PIXELS:
            return None
        if np.max(abs(step)) < 0.12:
            return float(dx), float(dy)
    return None


def fit_level(image, excluded, pattern=None):
    """Return a supported plane plus dark correction and explicit fallback reasons.

    The fit sees only the science observation, detector mask and a split-dark
    pattern. Without adequate support, both returned maps are absent. A plane
    alone is independently allowed when the residual supports it.
    """
    data, bad = np.asarray(image), np.asarray(excluded)
    if data.ndim != 2 or bad.shape != data.shape or bad.dtype != np.bool_:
        raise ValueError("Expected an image and matching Boolean exclusions")
    if pattern is not None and (pattern.level.shape != data.shape or pattern.supported.shape != data.shape):
        raise ValueError("Dark and science detector grids differ")
    if min(data.shape) < 96:
        return None, None, {"reason": "small_frame"}
    bad = bad | ~np.isfinite(data)
    tiles = _tiles(data, bad)
    if tiles is None:
        return None, None, {"reason": "unavailable_tiles"}
    x, y, row, col, plane, sector, usable, values, noise = tiles
    scatter = 1.2533 * noise / TILE
    shifted = None
    fit = None
    height, width = data.shape
    yy, xx = np.indices(data.shape, dtype=float)
    diagnostics = {"pixel_noise_adu": noise, "dark_attempted": pattern is not None}
    if pattern is not None:
        shift = _registered(pattern, x, y, plane, values, scatter)
        if shift is not None:
            dx, dy = shift
            support = _sample(pattern.supported.astype(float), yy - dy, xx - dx) >= 0.999
            if np.all(support[~bad]):
                predictor = _sample(pattern.level, y - dy, x - dx) / pattern.scale
                design = np.column_stack([plane, predictor])
                fit = _verified_fit(design, values, scatter, sector, row, col, usable)
                if fit is not None:
                    amplitude = float(fit[0][3] / pattern.scale)
                    if AMPLITUDE_BOUNDS[0] <= amplitude <= AMPLITUDE_BOUNDS[1]:
                        shifted = amplitude * _sample(pattern.level, yy - dy, xx - dx)
                        diagnostics.update(amplitude=amplitude, shift_xy=shift)
    reason = "dark_and_plane"
    if shifted is None:
        fit = _verified_fit(plane, values, scatter, sector, row, col, usable)
        reason = "plane"
    if fit is None:
        return None, None, dict(diagnostics, reason="unsupported_residual")
    coeff, report = fit
    level = coeff[0] + coeff[1] * (2 * xx / (width - 1) - 1) + coeff[2] * (2 * yy / (height - 1) - 1)
    if shifted is not None:
        level += shifted
        shifted = np.where(bad, 0.0, shifted).astype(np.float32)
    return level.astype(np.float32), shifted, dict(diagnostics, report=report, reason=reason)


def replace_level(estimate, level, excluded):
    """Use an offline level map only where the existing estimate was usable."""
    if (level is None or estimate.level_status != "measured" or estimate.noise_status != "measured"
            or estimate.spatial_background is None or not estimate.spatial):
        return estimate
    if level.shape != estimate.back.shape or excluded.shape != level.shape or excluded.dtype != np.bool_:
        raise ValueError("Expected a replacement level and Boolean mask on the original detector grid")
    invalid = estimate.spatial_background.invalid_mask
    bad = excluded if invalid is None else excluded | invalid
    if not np.any(~bad) or not np.isfinite(level[~bad]).all():
        return estimate
    back = np.where(bad, estimate.back, level)
    spatial = replace(estimate.spatial_background, background_map=back)
    return replace(estimate, back=back, spatial_background=spatial, level_summary=float(np.median(back[~bad])),
                   level_definition="median of dark-supported experimental sky over usable pixels")
