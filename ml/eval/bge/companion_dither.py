"""A two-exposure, known-translation check for native companion photometry."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import hypot

from . import companions
from . import sparse_pupils as sparse


@dataclass(frozen=True)
class Dither:
    dx: float
    dy: float
    tolerance_px: float = 1.35

    def aligned(self, row):
        return dict(row, x=row["x"] - self.dx, y=row["y"] - self.dy)


@dataclass(frozen=True)
class Result:
    matches: list[tuple[dict, dict]]
    measurements: list[tuple[sparse.Measurement, sparse.Measurement]]
    reasons: dict[str, int]


def _anchor_pairs(stations, dither):
    rows = [[p for p in station.exposure.radial if p["snr"] >= 6] for station in stations]
    aligned = [dither.aligned(p) for p in rows[1]]
    matches = companions._matches(rows[0], aligned, dither.tolerance_px)
    return [(rows[0][i], rows[1][j]) for i, j in matches.items()]


def _aligned_donors(station, dither):
    return replace(
        station,
        donors=tuple(replace(p, x=p.x - dither.dx, y=p.y - dither.dy) for p in station.donors),
    )


def verify(first, second, dither):
    """Verify observed positions against independently supplied detector motion."""
    stations = first, second
    anchors = _anchor_pairs(stations, dither)
    if len(anchors) < 3:
        return Result(anchors, [], {"insufficient_dither_support": 1})
    aligned_stations = first, _aligned_donors(second, dither)
    measurements = []
    reasons = {}
    for a, b in anchors:
        crowded = any(
            2.5 < hypot(p["x"] - row["x"], p["y"] - row["y"]) < 1.92 * row["r"]
            for station, row in zip(stations, (a, b), strict=True)
            for p in station.anchors
        )
        if crowded:
            reason = "existing_neighbor"
        else:
            tracks = sparse._tracks(aligned_stations, (a, dither.aligned(b)))
            result = sparse.search(stations, (a, b), tracks, 1)
            reason = result.reason
            if result.measurements is not None:
                p, q = [m.candidate for m in result.measurements]
                residual = hypot(q.x - p.x - dither.dx, q.y - p.y - dither.dy)
                if residual <= dither.tolerance_px:
                    measurements.append(result.measurements)
                else:
                    reason = "companion_dither_disagreement"
        reasons[reason] = reasons.get(reason, 0) + 1
    return Result(anchors, measurements, reasons)
