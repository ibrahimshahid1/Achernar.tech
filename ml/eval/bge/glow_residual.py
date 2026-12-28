"""Broad-pupil photometry on independently estimated detector background."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from . import glow_pupils, pupil_edges, pupil_search, scenarios


ANGLES = np.arange(64) * (2 * np.pi / 64)
C, S = np.cos(ANGLES), np.sin(ANGLES)
DIRECTION = np.column_stack((np.ones_like(C), C, S))


def recenter(image, bad, noise, x, y, radius):
    """Fit the visible outer rim using detector-supported angular sectors."""
    original = x, y, radius
    # Export a continuous exclusion map for bilinear support checks.
    invalid = np.asarray(bad, dtype=np.float32)
    for scale, limit in ((.27, 2.7), (.15, 1.8)):
        offset = max(5., scale * radius)
        rings = radius + np.arange(-offset, offset + .25, .5)
        coords = y + rings[:, None] * S, x + rings[:, None] * C
        supported = ~ndimage.map_coordinates(invalid, coords, order=1, cval=1.0, prefilter=False).any(axis=0)
        levels = ndimage.map_coordinates(image, coords, order=1, prefilter=False)
        slope = -2. * ndimage.gaussian_filter1d(levels, 2.6, axis=0, order=1)
        peaks = slope.argmax(axis=0)
        signs = supported & (peaks >= 3) & (peaks < len(rings) - 3) & (slope.max(axis=0) > .48 * noise)
        edge = rings[peaks]
        for cutoff in (max(3.8, limit), limit):
            if signs.sum() < 42 or np.min(signs.reshape(4, -1).sum(axis=1)) < 7:
                return None
            fit = np.linalg.lstsq(DIRECTION[signs], edge[signs], rcond=None)[0]
            signs &= abs(edge - DIRECTION @ fit) < cutoff
        if signs.sum() < 42 or np.min(signs.reshape(4, -1).sum(axis=1)) < 7:
            return None
        radius, dx, dy = fit
        x, y = x + dx, y + dy
        if not (29. <= radius <= 52. and abs(radius / original[2] - 1.) <= .27
                and np.hypot(x - original[0], y - original[1]) <= 12.):
            return None
    return float(x), float(y), float(radius), int(signs.sum())


def aperture(image, bad, noise, geometry, neighbors=()):
    """Measure signed flux inside the rim and report the separate photocenter."""
    x, y, radius, sectors = geometry
    half = int(np.ceil(1.24 * radius)) + 1
    ix, iy = round(x), round(y)
    y0, x0 = iy - half, ix - half
    yy, xx = np.mgrid[y0:iy + half + 1, x0:ix + half + 1]
    delta_x, delta_y = xx - x, yy - y
    dist = np.hypot(delta_x, delta_y)
    inside = (xx >= 0) & (yy >= 0) & (xx < image.shape[1]) & (yy < image.shape[0])
    valid = np.zeros(dist.shape, dtype=bool)
    valid[inside] = ~bad[yy[inside], xx[inside]]
    pixels = np.zeros(dist.shape, dtype=float)
    pixels[valid] = image[yy[valid], xx[valid]]
    for qx, qy, qr, _ in neighbors:
        length = np.hypot(qx - x, qy - y)
        if .55 * radius < length < 2.55 * radius:
            valid &= np.hypot(xx - qx, yy - qy) > qr + 2.

    # The fitted field sky is already subtracted. A small collar median
    # anchors only the local zero point, using unaffected observed pixels.
    annulus = (dist > .55 * radius) & (dist < .83 * radius)
    core = dist < .17 * radius
    collar = (dist > 1.13 * radius) & (dist < 1.24 * radius)
    angular = np.floor(np.mod(np.arctan2(delta_y, delta_x), 2 * np.pi) * (4 / np.pi)).astype(int)
    contrast = []
    for i in range(8):
        section = valid & (angular == i)
        a, b, c = [pixels[section & part] for part in (annulus, core, collar)]
        if min(a.size, b.size, c.size) >= 8:
            contrast.append(np.median(a) - max(np.median(b), np.median(c)))
    if len(contrast) < 7 or np.count_nonzero(np.asarray(contrast) > 1.8 * noise) < 7 or np.median(contrast) < 2.5 * noise:
        return None
    if np.count_nonzero(collar & valid) < 0.45 * collar.sum():
        return None
    zero = float(np.median(pixels[collar & valid]))
    if abs(zero) > 1.75 * noise:
        return None

    reach = radius + 4.8
    weights = (dist < reach - .72).astype(float)
    border = np.abs(dist - reach) <= .72
    bx, by = delta_x[border], delta_y[border]
    weights[border] = np.clip(scenarios.circle_pixel_overlap(bx - .5, bx + .5, by - .5, by + .5, reach), 0, 1)
    lost_area = float(weights[~valid].sum() / weights.sum())
    if lost_area > .015:
        return None

    flux = weights * np.where(valid, pixels - zero, 0.)
    total = float(flux.sum())
    if not total > 15 * noise * np.linalg.norm(weights):
        return None
    fx, fy = float((flux * delta_x).sum() / total), float((flux * delta_y).sum() / total)
    if np.hypot(fx, fy) > .26 * radius:
        return None
    photocenter = x + fx, y + fy
    hfr, _ = scenarios.numerical_hfr(scenarios.Stamp(flux, x0, y0, 1.5 * radius), *photocenter)
    if hfr is None or not .60 * radius <= hfr <= .87 * radius:
        return None
    return dict(x=x, y=y, r=radius, hfr_px=hfr, photocenter_xy=photocenter,
                lost_area=lost_area, sectors=sectors, snr=float(np.median(contrast) / noise))


def measure(residual, excluded, radial):
    """Score fixed hypotheses and a separate broad-rim discovery experiment."""
    image, bad = np.asarray(residual, np.float32), np.asarray(excluded)
    if image.ndim != 2 or bad.shape != image.shape or bad.dtype != np.bool_:
        raise ValueError("Expected an image and matching Boolean exclusions")
    bad = bad | ~np.isfinite(image)
    noise = glow_pupils._scatter(image, bad)
    if noise <= 0 or not np.isfinite(noise):
        return [], [], radial
    z = np.where(bad, 0., image - np.median(image[~bad]))
    clipped = np.clip(z, -35 * noise, 45 * noise)
    candidates = [(p["x"], p["y"], p["r"]) for p in radial]
    candidates.extend(pupil_search._candidates(clipped, noise))
    candidates.extend(pupil_edges._votes(clipped, bad, noise))
    geometry = []
    invalid = bad.astype(np.float32)
    for x, y, radius in candidates:
        if not 30 <= radius <= 51 or any(np.hypot(a - x, b - y) < .5 * r for a, b, r, _ in geometry):
            continue
        fitted = recenter(z, invalid, noise, x, y, radius)
        if fitted is not None and all(np.hypot(a - fitted[0], b - fitted[1]) >= .5 * r for a, b, r, _ in geometry):
            geometry.append(fitted)
    fixed = [(p["x"], p["y"], p["r"], p["sectors"]) for p in radial if p["r"] >= 29.]
    # Calibrated residual is already centered at the background. Unlike z,
    # it retains that zero point even if sources cover most of the frame.
    direct = [a for q in fixed if (a := aperture(image, bad, noise, q, geometry)) is not None]
    proposed = [a for q in geometry if (a := aperture(image, bad, noise, q, geometry)) is not None]
    supported = [a for a in proposed if sum(abs(b["r"] / a["r"] - 1.) <= .12 for b in proposed) >= 3]
    return direct, supported, replace_widths(radial, direct)


def replace_widths(radial, direct):
    """Keep accepted identities and only replace a compatible in-place width."""
    fixed = {(p["x"], p["y"]): p for p in direct}
    measured = []
    for p in radial:
        new = fixed.get((p["x"], p["y"]))
        if new is None or abs(new["hfr_px"] - p["hfr_px"]) > 1.5:
            measured.append(p)
        else:
            measured.append(dict(p, hfr_px=new["hfr_px"], photocenter_xy=new["photocenter_xy"], lost_area=new["lost_area"]))
    return measured
