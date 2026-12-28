"""Opt-in pupil hypotheses when a field has resolved bright references."""

from __future__ import annotations

import numpy as np

from . import pupil_search


def supplement(original, proposed):
    """Keep the original catalog and add only spatially distinct pupils."""
    result = list(original)
    for item in proposed:
        if all(np.hypot(item["x"] - p["x"], item["y"] - p["y"]) >= 0.7 * max(item["r"], p["r"]) for p in result):
            result.append(item)
    return result


def _scatter(image, bad):
    h, w = (np.array(image.shape) // 2) * 2
    z = image[:h, :w]
    finite = ~bad[:h, :w].reshape(h // 2, 2, w // 2, 2).any((1, 3))
    if not finite.any():
        return 0.0
    # Select usable samples before subtraction so NaNs and saturated values
    # cannot contribute even temporarily to the finite-noise estimate.
    mixed = (z[::2, ::2][finite] - z[1::2, ::2][finite] - z[::2, 1::2][finite] + z[1::2, 1::2][finite]) / 2
    return float(np.median(np.abs(mixed)) / .67449)


def _sector_test(image, bad, item, noise):
    x, y, r = item["x"], item["y"], item["r"]
    half = int(np.ceil(1.23 * r)) + 1
    ix, iy = round(x), round(y)
    if min(ix, iy, image.shape[1] - 1 - ix, image.shape[0] - 1 - iy) < half:
        return False
    patch = np.s_[iy - half:iy + half + 1, ix - half:ix + half + 1]
    yy, xx = np.mgrid[patch]
    distance = np.hypot(xx - x, yy - y) / r
    if np.any(bad[patch] & (distance < 1.22)):
        return False
    sector = np.floor(np.mod(np.arctan2(yy - y, xx - x), 2 * np.pi) / (np.pi / 4)).astype(int)
    core, annulus, collar = distance < .19, (distance > .52) & (distance < .83), (distance > 1.10) & (distance < 1.21)
    z = image[patch]
    strength = []
    for s in range(8):
        area = sector == s
        p, q, t = [z[area & part] for part in (core, annulus, collar)]
        if min(len(p), len(q), len(t)) < 8:
            return False
        strength.append(np.median(q) - max(np.median(p), np.median(t)))
    return np.count_nonzero(np.asarray(strength) > 0.80 * noise) >= 7 and np.median(strength) > 1.45 * noise


def recover(image, excluded, strong):
    """Extend the resolved list using its scale and the candidate's own sectors.

    The proposed ring needs contrast against both the center and the outer
    sky in seven of eight sectors. Excluded pixels cannot support a fit.
    Like the original pupil detector, this measures shapes in a single frame.
    """
    z, bad = np.asarray(image, dtype=np.float32), np.asarray(excluded)
    if z.ndim != 2 or bad.shape != z.shape or bad.dtype != np.bool_:
        raise ValueError("Expected an image and matching Boolean exclusions")
    if len(strong) < 3:
        return strong, 0
    bad = bad | ~np.isfinite(z)
    radii = np.array([p["r"] for p in strong])
    middle = np.median(radii)
    peers = [p for p in strong if abs(p["r"] / middle - 1) < 0.10]
    if len(peers) < 3 or 4 * len(peers) < 3 * len(strong):
        return strong, 0
    scatter = _scatter(z, bad)
    if not np.isfinite(scatter) or scatter <= 0:
        return strong, 0
    z = np.where(bad, 0, z - np.median(z[~bad]))
    ratio = np.median([p["hfr_px"] / p["r"] for p in peers])
    candidates = pupil_search._candidates(np.clip(z, -40 * scatter, 60 * scatter), 0.52 * scatter)
    proposed = []
    tested = 0
    for x, y, r in candidates:
        if abs(r / middle - 1) > 0.22:
            continue
        if any(np.hypot(x - p["x"], y - p["y"]) < 1.05 * (p["r"] + middle) for p in strong):
            continue
        tested += 1
        p = pupil_search._measure(z, bad, 0.52 * scatter, x, y, r)
        if p is None or abs(p["r"] / middle - 1) > 0.10 or abs(p["hfr_px"] / p["r"] - ratio) > 0.055:
            continue
        if _sector_test(z, bad, p, scatter):
            proposed.append(dict(p, snr=p["snr"] * .52, method="coherent_peer_radius"))
    return supplement(strong, proposed), tested
