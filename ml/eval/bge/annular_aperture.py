"""Offline fractional aperture for reliably hollow, already accepted sources."""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import map_coordinates

from .aperture_shapes import paired_hfr


MINIMUM_HFR = 3.0
RING_RADII = (.52, .67, .82, .97, 1.12, 1.27)
ANGLES = 2 * np.pi * np.arange(24) / 24


def classify_hollow(crop, level, noise, hfr, center):
    """Measure the coherent positive wall and central deficit in a fixed crop."""
    if hfr < MINIMUM_HFR or center is None or not np.isfinite(center).all():
        return dict(eligible=False, reason="small_or_unmeasured")
    image = np.asarray(crop, dtype=float)
    if image.ndim != 2 or not image.size:
        return dict(eligible=False, reason="invalid_geometry")
    try:
        sky = np.broadcast_to(level, image.shape)
        rms = np.broadcast_to(noise, image.shape)
    except ValueError:
        return dict(eligible=False, reason="invalid_geometry")
    residual = image - sky
    if not (np.isfinite(residual).all() and np.isfinite(rms).all() and np.all(rms > 0)):
        return dict(eligible=False, reason="invalid_sky_or_noise")
    cx, cy = center
    radii = np.asarray(RING_RADII)[:, None] * hfr
    y = cy + radii * np.sin(ANGLES)
    x = cx + radii * np.cos(ANGLES)
    if (np.min(x) < 0 or np.min(y) < 0 or np.max(x) > image.shape[1] - 1
            or np.max(y) > image.shape[0] - 1):
        return dict(eligible=False, reason="insufficient_ring_extent")
    ring = map_coordinates(residual, [y, x], order=1, prefilter=False)
    sigmas = map_coordinates(rms, [y, x], order=1, prefilter=False)
    peak_row = int(np.argmax(np.median(ring, axis=1)))
    core_x = np.r_[cx, cx + .2 * hfr * np.cos(ANGLES[::3])]
    core_y = np.r_[cy, cy + .2 * hfr * np.sin(ANGLES[::3])]
    core = float(np.median(map_coordinates(residual, [core_y, core_x], order=1, prefilter=False)))
    ring_level = float(np.median(ring[peak_row]))
    sigma = float(np.median(sigmas[peak_row]))
    sectors = int(np.count_nonzero((ring[peak_row] >= 6 * sigmas[peak_row])
                                   & (ring[peak_row] - core >= 4 * sigmas[peak_row])))
    eligible = (ring_level >= 6 * sigma and ring_level - core >= max(.2 * ring_level, 4 * sigma)
                and sectors >= 18)
    return dict(eligible=bool(eligible), reason=None if eligible else "insufficient_hollow_evidence",
                ring_radius_px=float(radii[peak_row, 0]), ring_level=ring_level, core_level=core,
                ring_rms=sigma, supported_sectors=sectors)


def selective_width(crop, level, noise, whole, pair=None):
    """Return a selective fractional HFR and retain the original accepted width on refusal.

    Call after the existing detector, star, crop and mask gates have accepted
    the source. ``whole`` is its accepted width, in pixels. Supply ``pair``
    when a caller already computed the shared paired aperture diagnostics.
    """
    if not (math.isfinite(whole) and whole > 0):
        raise ValueError("Expected an accepted whole-pixel HFR")
    if whole < MINIMUM_HFR:
        return dict(eligible=False, reason="small_or_unmeasured", hfr_px=whole, applied=False)
    if pair is None:
        pair = paired_hfr(crop, level, noise)
    evidence = classify_hollow(crop, level, noise, whole, pair["center_xy"])
    if not evidence["eligible"]:
        return dict(evidence, hfr_px=whole, applied=False)
    fractional = pair["fractional"]
    width = fractional["hfr_px"]
    if fractional["reason"] is not None or width is None or not (math.isfinite(width) and width > 0):
        return dict(evidence, hfr_px=whole, applied=False, reason="fractional_refused")
    return dict(evidence, hfr_px=width, applied=True)
