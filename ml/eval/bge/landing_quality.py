"""Image-only comparison of a landing exposure with repeated scan images."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, sqrt

import numpy as np
from scipy import ndimage, optimize

from . import metrics, scenarios

APERTURE_PX = 6.5
CORE_PX = 1.5
PATCH_PX = 13
MATCH_PX = 2.3
MIN_TRACKS = 3
# Ratios carry the direction of degradation. A cutoff of zero flags any
# measured deterioration relative to the selected in-scan reference.
CUTOFFS = {
    "area": (0.0, 0.025, 0.05, 0.10, 0.15, 0.25, 0.40),
    "hfr": (0.0, 0.0125, 0.025, 0.05, 0.075, 0.125, 0.20),
    "core": (0.0, 0.0125, 0.025, 0.05, 0.075, 0.125, 0.20),
}


@dataclass(frozen=True)
class Star:
    x: float
    y: float
    flux: float
    area: float
    hfr: float
    core: float

    @property
    def xy(self):
        return self.x, self.y


@dataclass(frozen=True)
class Comparison:
    reason: str
    reference_tracks: int
    final_stars: int
    matched: int
    area: float | None = None
    hfr: float | None = None
    core: float | None = None


def _weights(x, y, radius):
    dx, dy = np.abs(x), np.abs(y)
    near = np.hypot(np.maximum(dx - 0.5, 0.0), np.maximum(dy - 0.5, 0.0))
    far = np.hypot(dx + 0.5, dy + 0.5)
    weights = (far <= radius).astype(float)
    partial = (near < radius) & (far > radius)
    u, v = x[partial], y[partial]
    weights[partial] = scenarios.circle_pixel_overlap(u - 0.5, u + 0.5, v - 0.5, v + 0.5, radius)
    return weights


def _plane(patch, valid, sky, x, y):
    support = sky & valid
    if np.count_nonzero(support) < 0.72 * np.count_nonzero(sky):
        return None
    plane = np.stack((np.ones_like(x), x, y), axis=-1)
    keep = support.copy()
    for _ in range(2):
        coeff, _, rank, _ = np.linalg.lstsq(plane[keep], patch[keep], rcond=None)
        if rank != 3:
            return None
        residual = patch - plane @ coeff
        values = residual[support]
        middle = np.median(values)
        scatter = float(1.4826 * np.median(np.abs(values - middle)))
        if scatter <= 0:
            return None
        keep = support & (np.abs(residual - middle) < 3.5 * scatter)
    if np.mean(keep[support]) < 0.88:
        return None
    return residual, scatter


def _measure(image, valid, u, v, gain):
    h, w = image.shape
    s = PATCH_PX
    if u < s or v < s or u + s >= w or v + s >= h:
        return None
    region = np.s_[v - s : v + s + 1, u - s : u + s + 1]
    yy, xx = np.mgrid[-s : s + 1, -s : s + 1]
    radius = np.hypot(xx, yy)
    usable = valid[region]
    local = _plane(image[region], usable, (radius >= 8.5) & (radius <= 12.0), xx, yy)
    if local is None:
        return None
    residual, noise = local
    core = np.where(usable & (radius <= 4.5), np.maximum(residual - 3.0 * noise, 0.0), 0.0)
    total = np.sum(core)
    if total <= 0.0:
        return None
    dx, dy = np.sum(xx * core) / total, np.sum(yy * core) / total
    if np.hypot(dx, dy) > 2.0:
        return None
    x, y = xx - dx, yy - dy
    aperture = _weights(x, y, APERTURE_PX)
    inside = aperture > 0.0
    if np.any(inside & ~usable):
        return None
    p, a = residual[inside], aperture[inside]
    # The local sky variance is measured. The nonnegative source component
    # contributes additional shot variance using calibrated detector gain.
    var = noise**2 + np.maximum(p, 0.0) / gain
    flux = float(a @ p)
    flux_var = float(a**2 @ var)
    power = float(a @ (p**2 - var))
    if flux <= 8.0 * sqrt(flux_var) or power <= 0.0:
        return None
    area = (flux**2 - flux_var) / power
    if not 1.0 <= area <= np.pi * APERTURE_PX**2:
        return None
    x, y = x[inside], y[inside]
    core_fraction = float(_weights(x, y, CORE_PX) @ p) / flux
    if not 0.015 < core_fraction <= 1.1:
        return None
    hfr = optimize.brentq(lambda r: float(_weights(x, y, r) @ p) - 0.5 * flux, 0.0, APERTURE_PX, xtol=1e-4)
    return Star(float(u + dx), float(v + dy), flux, float(area), float(hfr), core_fraction)


def measure(image, excluded, *, gain):
    """Detect and measure compact peaks from linear samples and an exclusion mask."""
    z, bad = np.asarray(image, dtype=float), np.asarray(excluded)
    if z.ndim != 2 or bad.shape != z.shape or bad.dtype != np.bool_:
        raise ValueError("Expected a 2D image and matching Boolean exclusion mask")
    if not isfinite(gain) or gain <= 0.0:
        raise ValueError("Expected calibrated positive detector gain")
    good = ~bad & np.isfinite(z)
    if not good.any():
        return ()
    fill = np.where(good, z, float(np.median(z[good])))
    narrow = ndimage.gaussian_filter(fill, 1.05)
    broad = ndimage.gaussian_filter(fill, 5.0)
    contrast = narrow - broad
    usable = good & (ndimage.minimum_filter(good, 3))
    if not usable.any():
        return ()
    level = float(np.median(contrast[usable]))
    scatter = float(1.4826 * np.median(np.abs(contrast[usable] - level)))
    if scatter <= 0.0:
        return ()
    maxima = (contrast == ndimage.maximum_filter(contrast, 9)) & usable
    peaks = np.argwhere(maxima & (contrast > level + 5.5 * scatter))
    stars = [_measure(fill, good, int(u), int(v), gain) for v, u in peaks]
    return tuple(star for star in stars if star is not None)


def _match(stars, references):
    return metrics.match_greedy(
        [s.xy for s in stars], [r.xy for r in references], [MATCH_PX] * len(references)
    )


def _median_star(stars):
    return Star(
        *(
            float(np.median([getattr(star, key) for star in stars]))
            for key in ("x", "y", "flux", "area", "hfr", "core")
        )
    )


def reference_tracks(repeats):
    """Keep peaks supported by a majority of three observed station repeats."""
    if len(repeats) != 3:
        return ()
    anchor_id = max(range(len(repeats)), key=lambda i: len(repeats[i]))
    anchor = repeats[anchor_id]
    tracks = [[star] for star in anchor]
    for index, repeat in enumerate(repeats):
        if index != anchor_id:
            for source, target, _ in _match(repeat, anchor):
                tracks[target].append(repeat[source])
    return tuple(_median_star(track) for track in tracks if len(track) >= 2)


def compare(references, final):
    """Compare median fractional changes over spatially matched observed stars."""
    if len(references) < MIN_TRACKS:
        return Comparison("insufficient_reference", len(references), len(final), 0)
    links = [(final[i], references[j]) for i, j, _ in _match(final, references)]
    if len(links) < MIN_TRACKS:
        return Comparison("insufficient_matches", len(references), len(final), len(links))
    # Throughput can change globally. Reject inconsistent *relative* fluxes,
    # as can occur beside glow or at an accidentally aligned peak.
    throughput = np.median([a.flux / b.flux for a, b in links])
    links = [(a, b) for a, b in links if 0.65 <= (a.flux / b.flux) / throughput <= 1.35]
    if len(links) < MIN_TRACKS:
        return Comparison("inconsistent_flux", len(references), len(final), len(links))
    area = float(np.median([a.area / b.area - 1.0 for a, b in links]))
    hfr = float(np.median([a.hfr / b.hfr - 1.0 for a, b in links]))
    core = float(np.median([b.core / a.core - 1.0 for a, b in links]))
    return Comparison("measured", len(references), len(final), len(links), area, hfr, core)


def gate(evidence, metric, threshold):
    """Return the observational action. A caller handles an unsupported decline."""
    value = getattr(evidence, metric)
    if evidence.reason != "measured" or value is None:
        return "unsupported"
    if threshold is not None and value > threshold:
        return "flag"
    return "keep"
