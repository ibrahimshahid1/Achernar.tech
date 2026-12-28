"""Selective companion subtraction with independent primary aperture measurements."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot

import numpy as np

from . import companion_dither as motion
from . import empirical_pupils as peer
from . import sparse_pupils as sparse


@dataclass(frozen=True)
class Photometry:
    flux: float
    hfr: float


@dataclass(frozen=True)
class Aperture:
    x: np.ndarray
    y: np.ndarray
    distance: np.ndarray
    values: np.ndarray

    def measure(self, values):
        total = float(values.sum())
        if total <= 0:
            return None
        cumulative = np.cumsum(values)
        index = int(np.argmax(cumulative >= 0.5 * total))
        if index == 0:
            return None
        fraction = (0.5 * total - cumulative[index - 1]) / (cumulative[index] - cumulative[index - 1])
        radius = self.distance[index - 1] + fraction * (self.distance[index] - self.distance[index - 1])
        return Photometry(total, float(radius))

    def model_light(self, measurement):
        q = measurement.candidate
        return q.flux_adu * measurement.template.evaluate(self.x, self.y, (q.x, q.y), q.radius)


def prepare(station, row):
    """Hold the original measured center, aperture and sky fixed across arms."""
    x, y, radius = row["x"], row["y"], row["r"]
    exposure = station.exposure
    patch = peer._patch(exposure, x, y, 2.68 * radius)
    if patch is None:
        h, w = exposure.image.shape
        if min(x, y, w - 1 - x, h - 1 - y) < 1.18 * radius:
            return None
        half = 2.68 * radius
        x0, x1 = max(0, int(x - half)), min(w, int(x + half) + 1)
        y0, y1 = max(0, int(y - half)), min(h, int(y + half) + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        data, bad = exposure.image[y0:y1, x0:x1], exposure.bad[y0:y1, x0:x1]
        patch = data, bad, xx, yy
    data, bad, xx, yy = patch
    distance = np.hypot(xx - x, yy - y)
    inside = distance <= 1.18 * radius
    if bad[inside].any():
        return None
    outside = (distance >= 2.36 * radius) & (distance <= 2.65 * radius) & ~bad
    for other in station.anchors:
        if hypot(x - other["x"], y - other["y"]) > 2.5:
            outside &= np.hypot(xx - other["x"], yy - other["y"]) > 1.3 * other["r"]
    if outside.sum() < 60:
        return None
    sky = peer._plane(data, (xx - x) / radius, (yy - y) / radius, outside)
    order = np.argsort(distance[inside], kind="stable")
    return Aperture(xx[inside][order], yy[inside][order], distance[inside][order], (data - sky)[inside][order])


def _measure(apertures, source=None):
    return tuple(
        None if aperture is None else aperture.measure(
            aperture.values if source is None else aperture.values - aperture.model_light(source[i])
        )
        for i, aperture in enumerate(apertures)
    )


def _shift(values):
    return values[1].hfr - values[0].hfr


def select(apertures, analytic, empirical):
    """Apply a peer-guided correction only with independent corroboration."""
    uncorrected = _measure(apertures)
    if None in uncorrected:
        return uncorrected, "primary_support"
    if analytic is None or empirical is None:
        return uncorrected, "companion_support"
    for a, b in zip(analytic, empirical, strict=True):
        a, b = a.candidate, b.candidate
        if hypot(a.x - b.x, a.y - b.y) > 1.0 or max(a.flux_adu, b.flux_adu) > 1.25 * min(a.flux_adu, b.flux_adu):
            return uncorrected, "companion_disagreement"
    updated = _measure(apertures, empirical)
    if None in updated:
        return uncorrected, "subtraction_support"
    if any(
        abs(a.hfr - b.hfr) > 0.65 or not 0.80 * a.flux <= b.flux <= a.flux
        for a, b in zip(uncorrected, updated, strict=True)
    ):
        return uncorrected, "endpoint_change"
    if abs(_shift(uncorrected) - _shift(updated)) > 0.50:
        return uncorrected, "trend_change"
    return updated, "accepted"


def trial(stations, dither):
    """Return three paired measurements using the same independently matched anchors."""
    a, b = stations
    anchors = motion._anchor_pairs(stations, dither)
    shifted = a, motion._aligned_donors(b, dither)
    results = []
    for left, right in anchors:
        pair = left, right
        apertures = tuple(prepare(station, row) for station, row in zip(stations, pair, strict=True))
        uncorrected = _measure(apertures)
        sources = [None, None]
        reasons = ["anchor_support", "anchor_support"]
        crowded = any(
            2.5 < hypot(p["x"] - row["x"], p["y"] - row["y"]) < 1.92 * row["r"]
            for station, row in zip(stations, pair, strict=True) for p in station.anchors
        )
        if len(anchors) >= 3 and not crowded and None not in uncorrected:
            tracks = sparse._tracks(shifted, (left, dither.aligned(right)))
            for i in (0, 1):
                result = sparse.search(stations, pair, tracks, i)
                reasons[i] = result.reason
                if result.measurements is not None:
                    p, q = [m.candidate for m in result.measurements]
                    if hypot(q.x - p.x - dither.dx, q.y - p.y - dither.dy) <= dither.tolerance_px:
                        sources[i] = result.measurements
                    else:
                        reasons[i] = "companion_dither_disagreement"
        analytic = _measure(apertures, sources[0]) if sources[0] is not None else uncorrected
        if None in analytic:
            analytic, sources[0], reasons[0] = uncorrected, None, "subtraction_support"
        selective, reason = select(apertures, *sources)
        results.append(dict(
            anchors=pair, apertures=apertures, uncorrected=uncorrected, analytic=analytic,
            selective=selective, analytic_source=sources[0],
            selective_source=sources[1] if reason == "accepted" else None,
            reasons=(*reasons, reason),
        ))
    return results
