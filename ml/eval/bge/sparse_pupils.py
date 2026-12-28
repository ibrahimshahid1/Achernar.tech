"""Sparse, leave-target-out pupil templates for native development fields."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot

import numpy as np
from scipy import ndimage, special

from . import companions
from . import empirical_pupils as peer

D = peer.DISTANCE
HARMONICS = np.stack([peer.GX, peer.GY], axis=-1) / np.maximum(D[..., None], 0.1)
ANNULUS = (D > 0.51) & (D < 0.83)
RING_INDEX = np.rint(D / peer.GRID_STEP).astype(int)
RING_SUPPORT = D < 1.25


@dataclass(frozen=True)
class Measurement:
    candidate: peer.Candidate
    template: peer.Template


@dataclass(frozen=True)
class Decision:
    measurements: tuple[Measurement, Measurement] | None
    reason: str
    donor_tracks: int
    angular_disagreement: float


def _tracks(stations, anchors):
    """Associate measured peers across stations and remove the target region."""
    positions = [[dict(x=d.x, y=d.y) for d in s.donors] for s in stations]
    forward = companions._matches(*positions, 3.0)
    used = set(forward.values())
    tracks = [
        (d, stations[1].donors[forward[i]] if i in forward else None)
        for i, d in enumerate(stations[0].donors)
    ]
    tracks.extend((None, d) for j, d in enumerate(stations[1].donors) if j not in used)

    def distant(track):
        distances = [
            hypot(p.x - a["x"], p.y - a["y"])
            for p, a in zip(track, anchors, strict=True)
            if p is not None
        ]
        return float(np.mean(distances))

    def usable(track):
        return all(
            hypot(p.x - a["x"], p.y - a["y"]) > 3.10 * a["r"] + 1.46 * p.radius + 11
            and abs(p.radius / a["r"] - 1.0) < 0.18
            for p, a in zip(track, anchors, strict=True)
            if p is not None
        )

    return sorted((t for t in tracks if usable(t)), key=lambda t: (None in t, distant(t)))


def _radial(stamp):
    values = np.zeros(RING_INDEX.max() + 1)
    for i in np.unique(RING_INDEX[RING_SUPPORT]):
        values[i] = np.median(stamp[(RING_INDEX == i) & RING_SUPPORT])
    return np.maximum(values[RING_INDEX], 0)


def _analytic(radius, obstruction=0.31, seeing=1.35):
    blur = seeing / radius
    return special.ndtr((1.00 - D) / blur) - special.ndtr((obstruction - D) / blur)


def _donor_angular(donor):
    radial = _radial(donor.image)
    use = ANNULUS & (radial > 0)
    if use.sum() < 20:
        return np.zeros(2)
    ratio = np.clip(donor.image[use] / radial[use] - 1.0, -0.24, 0.24)
    return np.linalg.lstsq(HARMONICS[use], ratio, rcond=None)[0]


def _angular(tracks):
    estimates = [
        np.mean([_donor_angular(peer_) for peer_ in track if peer_ is not None], axis=0)
        for track in tracks
    ]
    if not estimates:
        return np.zeros(2), 0.0
    center = np.median(estimates, axis=0)
    scatter = float(np.median(np.linalg.norm(np.asarray(estimates) - center, axis=1)))
    # With few peers, the regularized template approaches a radial pupil.
    # The shrinkage also limits contamination by asymmetric donor wings.
    weight = len(estimates) / (len(estimates) + 2)
    return weight * np.clip(center, -0.18, 0.18), scatter


def _template(tracks, station, radius, angular, obstruction=0.31, seeing=1.35):
    local = [t[station] for t in tracks if t[station] is not None]
    if local:
        base = np.median([_radial(d.image) for d in local], axis=0)
    else:
        base = _analytic(radius, obstruction, seeing)
    shaped = ndimage.gaussian_filter(base * (1 + HARMONICS @ angular), 0.53)
    shaped[~RING_SUPPORT] = 0
    shaped /= shaped.sum() * peer.GRID_STEP**2
    order = np.argsort(D.ravel())
    cumulative = np.cumsum(shaped.ravel()[order])
    hfr = D.ravel()[order[np.searchsorted(cumulative, cumulative[-1] / 2)]]
    return peer.Template(shaped, float(hfr), tuple((d.x, d.y) for d in local))


def _folds(tracks, anchors):
    first, second = tracks[::2], tracks[1::2]
    a, scatter_a = _angular(first)
    b, scatter_b = _angular(second)
    scatter = max(scatter_a, scatter_b, float(np.linalg.norm(a - b)))
    templates = tuple(
        (_template(first, station, row["r"], a), _template(second, station, row["r"], b))
        for station, row in enumerate(anchors)
    )
    return templates, scatter


def _support(candidate, z):
    return candidate is not None and candidate.z >= z and min(candidate.halves) >= z * 0.39


def search(stations, anchors, tracks, budget):
    """Use independent donor folds, or an annular control for a single track."""
    peers = tracks[:budget]
    n = len(peers)
    if n == 0 and budget > 0:
        return Decision(None, "no_donors", 0, 0.0)
    if budget == 0:
        # A donor-free control uses two plausible pupil profiles to test
        # sensitivity to the radial assumption behind the same search.
        folds = tuple(
            (
                _template([], i, row["r"], np.zeros(2), 0.29, 1.25),
                _template([], i, row["r"], np.zeros(2), 0.34, 1.45),
            )
            for i, row in enumerate(anchors)
        )
        disagreement = 0.0
    else:
        folds, disagreement = _folds(peers, anchors)
    if disagreement > 0.13:
        return Decision(None, "donor_disagreement", n, disagreement)
    threshold = 10.0 if n <= 1 else 8.0 if n == 2 else 7.0
    discovery = [
        peer._fit_primary(station, row, fold[0])
        for station, row, fold in zip(stations, anchors, folds, strict=True)
    ]
    if any(p is None for p in discovery):
        return Decision(None, "primary_support", n, disagreement)
    hypotheses = [peer._search(local, fold[0]) for local, fold in zip(discovery, folds, strict=True)]
    if any(p is None or p[2] < threshold for p in hypotheses):
        return Decision(None, "search_support", n, disagreement)
    offsets = [np.asarray(xy[:2]) - p.center for xy, p in zip(hypotheses, discovery, strict=True)]
    if np.linalg.norm(offsets[0] - offsets[1]) > 2.4:
        return Decision(None, "discovery_position", n, disagreement)
    offset = np.mean(offsets, axis=0)
    validation = [
        peer._fit_primary(station, row, fold[1])
        for station, row, fold in zip(stations, anchors, folds, strict=True)
    ]
    if any(p is None for p in validation):
        return Decision(None, "validation_primary", n, disagreement)
    a = [
        peer._evaluate(local, fold[0], np.asarray(local.center) + offset)
        for local, fold in zip(discovery, folds, strict=True)
    ]
    b = [
        peer._evaluate(local, fold[1], np.asarray(local.center) + offset)
        for local, fold in zip(validation, folds, strict=True)
    ]
    if not all(_support(q, threshold) for q in (*a, *b)):
        return Decision(None, "validation_signal", n, disagreement)
    if any(hypot(p.x - q.x, p.y - q.y) > (1.35 if n <= 1 else 1.70) for p, q in zip(a, b, strict=True)):
        return Decision(None, "fold_position", n, disagreement)
    if any(max(p.flux_adu, q.flux_adu) > 1.36 * min(p.flux_adu, q.flux_adu) for p, q in zip(a, b, strict=True)):
        return Decision(None, "fold_flux", n, disagreement)
    final = [np.asarray((p.x, p.y)) - local.center for p, local in zip(b, validation, strict=True)]
    if np.linalg.norm(final[0] - final[1]) > 1.8:
        return Decision(None, "station_position", n, disagreement)
    ratios = [p.flux_adu / local.primary_flux for p, local in zip(b, validation, strict=True)]
    if min(ratios) < 0.025 or max(ratios) > 0.75 or max(ratios) > 1.40 * min(ratios):
        return Decision(None, "station_flux", n, disagreement)
    measured = tuple(Measurement(q, t[1]) for q, t in zip(b, folds, strict=True))
    return Decision(measured, "accepted", n, disagreement)
