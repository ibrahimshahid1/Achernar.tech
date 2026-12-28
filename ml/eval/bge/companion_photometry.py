"""Offline fixed-center aperture photometry for two overlapping pupils."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix, hstack


@dataclass(frozen=True)
class Profile:
    flux_adu: float
    hfr_px: float
    crest_snr: float


@dataclass(frozen=True)
class PairFit:
    profiles: tuple[Profile, Profile] | None
    reason: str | None
    residual_sigma: float | None = None
    centers: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None


def image_noise(image, bad):
    """Estimate pixel noise from complete 2 by 2 blocks."""
    h, w = (2 * (size // 2) for size in image.shape)
    z = image[:h, :w].astype(float)
    excluded = bad[:h, :w] | ~np.isfinite(z)
    use = ~excluded.reshape(h // 2, 2, w // 2, 2).any(axis=(1, 3))
    if not use.any():
        return 0.0
    difference = (z[::2, ::2] - z[1::2, ::2] - z[::2, 1::2] + z[1::2, 1::2]) * 0.5
    return float(np.median(abs(difference[use])) / 0.67449)


def _design(dx, dy, distances, radii):
    columns = []
    boundaries = []
    for distance, radius in zip(distances, radii, strict=True):
        count = int(np.ceil(1.20 * radius / 2.0))
        edges = np.linspace(0.0, 1.20 * radius, count + 1)
        use = distance < edges[-1]
        rows = np.flatnonzero(use)
        bins = np.searchsorted(edges, distance[use], side="right") - 1
        columns.append(csr_matrix((np.ones(len(rows)), (rows, bins)), shape=(len(dx), count)))
        boundaries.append(edges)
    sky = csr_matrix(np.column_stack([np.ones(len(dx)), dx, dy]))
    return hstack([*columns, sky], format="csr"), boundaries


def _solve(design, values, noise):
    # Only the sparse basis needs storage at pixel resolution. The small
    # system contains both pupils' radial bins and an affine background.
    weights = np.ones(len(values))
    for _ in range(3):
        transpose = design.T.multiply(weights)
        matrix = (transpose @ design).toarray()
        if np.min(matrix.diagonal()) < 2:
            return None
        try:
            coeff = np.linalg.solve(matrix, transpose @ values)
        except np.linalg.LinAlgError:
            return None
        residual = values - design @ coeff
        weights = np.minimum(1.0, 2.5 * noise / np.maximum(abs(residual), 1e-8))
    if not np.isfinite(coeff).all():
        return None
    return coeff, residual


def _profile(values, edges, radius, noise):
    mid = (edges[:-1] + edges[1:]) / 2
    crest = np.median(values[(mid > 0.53 * radius) & (mid < 0.79 * radius)])
    inside = np.median(values[mid < 0.17 * radius])
    outside = np.median(values[mid > 1.11 * radius])
    if min(crest, crest - inside) < 0.65 * noise:
        return None
    if abs(inside) > max(0.80 * noise, 0.54 * crest) or abs(outside) > max(0.65 * noise, 0.28 * crest):
        return None
    areas = np.pi * np.diff(edges**2)
    cumulative = np.r_[0.0, np.cumsum(values * areas)]
    half = cumulative[-1] / 2
    if half <= 0:
        return None
    i = int(np.argmax(cumulative >= half))
    fraction = (half - cumulative[i - 1]) / (cumulative[i] - cumulative[i - 1])
    hfr = np.sqrt(edges[i - 1] ** 2 + fraction * (edges[i] ** 2 - edges[i - 1] ** 2))
    if not 0.60 * radius <= hfr <= 0.89 * radius:
        return None
    return Profile(float(cumulative[-1]), float(hfr), float(crest / noise))


def _profiles(coeff, boundaries, radii, noise):
    start = 0
    output = []
    for edges, radius in zip(boundaries, radii, strict=True):
        stop = start + len(edges) - 1
        profile = _profile(coeff[start:stop], edges, radius, noise)
        if profile is None:
            return None
        output.append(profile)
        start = stop
    return tuple(output)


def _center_offsets(xx, yy, x, y, radii, distances, boundaries, coeff, residual, noise):
    """Estimate a bounded center correction from the radial-profile gradients."""
    columns = []
    start = 0
    for i, edges in enumerate(boundaries):
        mid = (edges[:-1] + edges[1:]) / 2.0
        stop = start + len(mid)
        profile_gradient = np.gradient(coeff[start:stop], mid)
        r = distances[:, i]
        # The outer rim carries astrometry without relying on the central
        # obstruction being circular or concentric.
        slope = np.interp(r, mid, profile_gradient, left=0.0, right=0.0)
        slope[(r < 0.69 * radii[i]) | (r > 1.15 * radii[i])] = 0.0
        slope = -slope / np.maximum(r, 1.0)
        columns.extend([slope * (xx - x[i]), slope * (yy - y[i])])
        start = stop
    gradient = np.column_stack(columns)
    weight = np.minimum(1.0, 3.0 * noise / np.maximum(abs(residual), 1e-8))
    weighted = gradient.T * weight
    normal = weighted @ gradient
    if min(normal.diagonal()) < (4 * noise) ** 2:
        return None
    try:
        offsets = np.linalg.solve(normal, weighted @ residual).reshape(2, 2)
    except np.linalg.LinAlgError:
        return None
    length = np.linalg.norm(offsets, axis=1)
    if not np.isfinite(offsets).all() or max(length) < 0.18:
        return None
    cap = min(2.4, 0.12 * np.hypot(x[0] - x[1], y[0] - y[1]))
    return offsets * np.minimum(1, cap / np.maximum(length, 1e-8))[:, None]


def fit_pair(image, bad, noise, centers):
    """Fit both pupils in one image using separate radial profiles.

    Interleaved pixel subfits test whether each pupil has stable flux and
    HFR when it is measured from disjoint subsets of the image pixels.
    """
    return _fit_pair(image, bad, noise, centers, recenter=True)


def _fit_pair(image, bad, noise, centers, recenter):
    x, y, radius = np.asarray(centers, dtype=float).T
    if not np.isfinite([x, y, radius]).all() or (radius < 15).any() or (radius > 52).any():
        return PairFit(None, "geometry")
    size = max(radius)
    if min(radius) < 0.85 * size or not 0.35 * size <= np.hypot(np.diff(x)[0], np.diff(y)[0]) <= 2.0 * size:
        return PairFit(None, "geometry")
    if not np.isfinite(noise) or noise <= 0:
        return PairFit(None, "noise")
    reach = np.maximum(1.40 * radius, 1.20 * radius + 5.0)
    lo = np.floor([min(y - reach), min(x - reach)]).astype(int)
    hi = np.ceil([max(y + reach), max(x + reach)]).astype(int) + 1
    if min(lo) < 0 or max(hi - image.shape) > 0:
        return PairFit(None, "footprint")
    cut = np.s_[lo[0] : hi[0], lo[1] : hi[1]]
    yy, xx = np.mgrid[cut]
    distances = np.hypot(xx[..., None] - x, yy[..., None] - y)
    within = (distances < reach).any(axis=-1)
    obs = image[cut][within].astype(float)
    if bad[cut][within].any() or not np.isfinite(obs).all():
        return PairFit(None, "footprint")
    dx, dy = (xx[within] - x.mean()) / size, (yy[within] - y.mean()) / size
    design, boundaries = _design(dx, dy, distances[within].T, radius)
    values = obs - np.median(obs)
    fit = _solve(design, values, noise)
    if fit is None:
        return PairFit(None, "conditioning")
    coeff, residual = fit
    residual_sigma = float(np.median(abs(residual - np.median(residual))) / (0.67449 * noise))
    if recenter:
        offsets = _center_offsets(
            xx[within], yy[within], x, y, radius, distances[within], boundaries, coeff, residual, noise
        )
        if offsets is not None:
            refined = np.column_stack([x + offsets[:, 0], y + offsets[:, 1], radius])
            alternative = _fit_pair(image, bad, noise, refined, recenter=False)
            if alternative.profiles is not None and alternative.residual_sigma <= residual_sigma - 0.006:
                return alternative
    if residual_sigma > 1.65:
        return PairFit(None, "residual", residual_sigma)
    profiles = _profiles(coeff, boundaries, radius, noise)
    if profiles is None:
        return PairFit(None, "profile", residual_sigma)
    # A sector partition can leave the center of one pupil unsampled.
    # Both checkerboard halves have support across the radial basis.
    checkerboard = (xx[within] + yy[within]) % 2 == 0
    splits = []
    for mask in (checkerboard, ~checkerboard):
        subfit = _solve(design[mask], values[mask], noise)
        subset = None if subfit is None else _profiles(subfit[0], boundaries, radius, noise)
        if subset is None:
            return PairFit(None, "split_support", residual_sigma)
        splits.append(subset)
    for first, second in zip(*splits, strict=True):
        if (
            abs(np.log(first.flux_adu / second.flux_adu)) > np.log(1.30)
            or abs(first.hfr_px - second.hfr_px) > max(0.70, 0.045 * size)
        ):
            return PairFit(None, "split_disagreement", residual_sigma)
    return PairFit(profiles, None, residual_sigma, tuple(tuple(map(float, row)) for row in centers))
