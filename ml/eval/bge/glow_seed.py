"""Fallback broad-pupil proposals using mask-normalized radial responses."""

from __future__ import annotations

import numpy as np
from scipy import ndimage, signal

from . import glow_pairs, glow_pupils, glow_recovery, glow_residual


SCALE_MULTIPLIERS = (.94, 1., 1.06)


def _radial_score(image, usable, radius):
    half = int(np.ceil(1.26 * radius))
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    distance = np.hypot(xx, yy) / radius
    means = []
    support = []
    for footprint, minimum in ((distance < .195, .65), ((distance > .53) & (distance < .84), .61),
                               ((distance > 1.11) & (distance < 1.26), .52)):
        weights = footprint.astype(np.float32) / np.count_nonzero(footprint)
        included = signal.fftconvolve(usable, weights, mode="same")
        numerator = signal.fftconvolve(image, weights, mode="same")
        valid = included >= minimum
        means.append(np.divide(numerator, included, out=np.zeros_like(numerator), where=valid))
        support.append(valid)
    core, rim, collar = means
    return np.where(np.logical_and.reduce(support), np.minimum(rim-core, rim-collar), -np.inf)


def _sector_geometry(image, invalid, noise, x, y, radius):
    """Use coherent measured rim contrast when single rays have too little signal."""
    offsets = np.array([-4., -2., 0., 2., 4.])
    dx, dy, dr = np.meshgrid(offsets, offsets, .75 * offsets, indexing="ij")
    cx, cy, radii = x + dx.ravel(), y + dy.ravel(), radius + dr.ravel()
    r = np.stack((.14 * radii, .70 * radii, radii - 3., radii + 3., 1.16 * radii), axis=1)
    coords = (cy[:, None, None] + r[..., None] * glow_residual.S,
              cx[:, None, None] + r[..., None] * glow_residual.C)
    valid = ndimage.map_coordinates(invalid, coords, order=1, cval=1., prefilter=False) == 0
    samples = ndimage.map_coordinates(image, coords, order=1, prefilter=False)
    core, ring, inside, outside, collar = samples.transpose(1, 0, 2)

    def contrast(values, support):
        counts = support.reshape(-1, 8, 8).sum(axis=2)
        sums = np.where(support, values, 0.).reshape(-1, 8, 8).sum(axis=2)
        means = np.divide(sums, counts, out=np.full(counts.shape, -np.inf), where=counts >= 3)
        return means, counts.sum(axis=1)

    observed_band = valid[:, [0, 1, 4]].all(axis=1)
    core_band, band_pixels = contrast(ring - core, observed_band)
    collar_band, _ = contrast(ring - collar, observed_band)
    band = np.minimum(core_band, collar_band)
    edge, edge_pixels = contrast(inside - outside, valid[:, 2:4].all(axis=1))
    stable = (band_pixels >= 34) & (edge_pixels >= 34)
    stable &= (band > .46 * noise).sum(axis=1) >= 6
    stable &= (edge > .32 * noise).sum(axis=1) >= 6
    band_score, edge_score = np.median(band, axis=1), np.median(edge, axis=1)
    stable &= (band_score >= .85 * noise) & (edge_score >= .55 * noise)
    if not stable.any():
        return None
    strength = np.minimum(band_score, 1.5 * edge_score)
    highest = int(np.argmax(np.where(stable, strength, -np.inf)))
    return float(cx[highest]), float(cy[highest]), float(radii[highest]), int(edge_pixels[highest])


def proposals(image, bad, primaries):
    """Propose only additional mask-censored geometry, using observed peers."""
    observed = np.asarray(image, dtype=np.float32)
    bad = np.asarray(bad)
    if observed.ndim != 2 or bad.shape != observed.shape or bad.dtype != np.bool_:
        raise ValueError("Expected an image and a matching Boolean detector mask")
    bad = bad | ~np.isfinite(observed)
    if len(primaries) < 3 or not bad.any() or float(bad.mean()) > .35:
        return [], 0
    noise = glow_pupils._scatter(observed, bad)
    if not np.isfinite(noise) or noise <= 0:
        return [], 0
    radii = np.asarray([p["r"] for p in primaries], dtype=float)
    radius = float(np.median(radii))
    if not 29. <= radius <= 52. or np.count_nonzero(abs(radii / radius - 1.) <= .11) < 3:
        return [], 0
    usable = (~bad).astype(np.float32)
    clipped = np.where(bad, 0., np.clip(observed - np.median(observed[~bad]), -35*noise, 45*noise))
    response = np.maximum.reduce([_radial_score(clipped, usable, radius*s) for s in SCALE_MULTIPLIERS])
    candidates = ndimage.distance_transform_edt(~bad) <= 1.19 * radius
    yy, xx = np.ogrid[:observed.shape[0], :observed.shape[1]]
    for p in primaries:
        candidates &= (xx - p["x"])**2 + (yy - p["y"])**2 >= (.60 * radius)**2
    response[~candidates] = -np.inf
    j, i = np.nonzero((response >= 1.02 * noise) & (response == ndimage.maximum_filter(response, size=9)))
    verified = []
    tested = 0
    invalid = bad.astype(np.float32)
    for k in np.argsort(-response[j, i], kind="stable")[:24]:
        x, y = int(i[k]), int(j[k])
        if any(np.hypot(q["x"]-x, q["y"]-y) < .55 * radius for q in verified):
            continue
        fit = None
        if response[y, x] >= 1.7 * noise:
            tested += 1
            fit = glow_recovery._partial_rim(clipped, invalid, noise, x, y, radius)
        if fit is None and response[y, x] >= 1.7 * noise:
            # Missing portions of a true pupil can pull the normalized
            # maximum toward the mask. Recheck an equal displacement on
            # each axis. The same observed-edge fit still has to pass.
            tested += 4
            alternatives = [glow_recovery._partial_rim(clipped, invalid, noise, x+dx, y+dy, radius)
                            for dx, dy in ((-4, 0), (4, 0), (0, -4), (0, 4))]
            supported = [f for f in alternatives if f is not None]
            if supported:
                fit = max(supported, key=lambda f: f[3])
        if fit is None:
            tested += 1
            fit = _sector_geometry(clipped, invalid, noise, x, y, radius)
        if fit is None:
            continue
        x, y, r, sectors = fit
        if abs(r / radius - 1.) > .11 or not glow_pairs._covered(bad, x, y, 1.18 * r):
            continue
        if any(np.hypot(q["x"]-x, q["y"]-y) < .55 * radius for q in [*primaries, *verified]):
            continue
        verified.append(dict(x=x, y=y, r=r, sectors=sectors, seed="mask_normalized", association_bound_px=5.))
    return verified, tested


FROZEN_PROPOSER = glow_recovery.censored_rims
FROZEN_RECOVERY = glow_recovery.recover


def fallback(image, bad, primaries):
    """Leave observed frozen proposals in force and search only when empty."""
    frozen, tested = FROZEN_PROPOSER(image, bad, primaries)
    if frozen:
        return frozen, tested
    added, extras = proposals(image, bad, primaries)
    return added, tested + extras


def recover(first, second, bad, guess, radius_bound, proposals=None, *, measure_width):
    """Associate provisional rims uniquely after independent confirmed motion."""
    if not proposals or not all(p.get("seed") == "mask_normalized" for p in proposals):
        return FROZEN_RECOVERY(first, second, bad, guess, radius_bound, proposals, measure_width=measure_width)
    gate, fit, motion = FROZEN_RECOVERY(first, second, bad, guess, radius_bound, measure_width=measure_width)
    dx, dy = motion
    links = []
    for i in gate["masked_hypotheses"]:
        q = second[i]
        for j, p in enumerate(proposals):
            if np.hypot(q["x"] - dx - p["x"], q["y"] - dy - p["y"]) <= p["association_bound_px"] \
                    and abs(q["r"] / p["r"] - 1.) <= .15:
                links.append((i, j))
    unique = [i for i, j in links if sum(ii == i for ii, _ in links) == 1 and sum(jj == j for _, jj in links) == 1]
    return dict(gate, masked_hypotheses=unique), fit, motion
