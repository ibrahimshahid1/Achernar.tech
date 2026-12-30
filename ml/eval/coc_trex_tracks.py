"""Require four-epoch celestial tracks in disjoint Gillam exposure groups."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from ml.eval import coc_trex_alignment as pairwise

TRACK_RADIUS = .8
MIN_SPAN = 2.
MIN_TRACKS = 6
# Column order at all entry points: target, 336 s, 1200 s, 06:03 auxiliary.
LAYERS = 4


def correspond(anchor, observations, expected):
    """Return destination indices for mutual, flux-compatible spatial associations."""
    source, dest = pairwise.point_neighbors(observations, anchor, expected, TRACK_RADIUS)
    offset = observations.yx[dest] - expected[source]
    chosen = pairwise.unique_matches(source, dest, offset, np.zeros(2))
    associated = np.full(len(anchor.yx), -1, dtype=int)
    associated[source[chosen]] = dest[chosen]
    return associated


def stationary_aliases(anchor, parity):
    """A persistent detector location could create a false moving-track association."""
    hits = np.zeros(len(anchor.yx), dtype=np.int8)
    for peers in parity[1:]:
        if len(peers.yx):
            distance, _ = cKDTree(peers.yx).query(anchor.yx, distance_upper_bound=TRACK_RADIUS)
            hits += np.isfinite(distance)
    return hits >= 2


def coverage(anchor, accepted):
    y, x = anchor.yx[accepted].T
    quadrants = int(np.unique((y > pairwise.CENTER) * 2 + (x > pairwise.CENTER)).size)
    return dict(tracks=int(np.count_nonzero(accepted)), quadrants=quadrants,
                supported=bool(np.count_nonzero(accepted) >= MIN_TRACKS and quadrants >= 3))


def measure(geometry, even, odd, exact, ages, *, stationary=False):
    """Score projected trajectories anchored on the independently denoised target."""
    if any(len(snapshots) != LAYERS for snapshots in (even, odd, exact, ages)):
        raise ValueError("Expected target and three distinct comparison epochs")
    if ages[0] != 0 or not np.isfinite(ages).all():
        raise ValueError("Expected finite ages relative to the target")
    anchor = even[0]
    expected = [geometry.project(anchor.yx, -age) if age else anchor.yx for age in ages]
    near_motion = np.linalg.norm(expected[1] - anchor.yx, axis=1)
    far_motion = np.linalg.norm(expected[2] - anchor.yx, axis=1)
    eligible = (near_motion >= MIN_SPAN) & (far_motion >= MIN_SPAN)
    aliases = stationary_aliases(anchor, odd)
    dual = np.ones(len(anchor.yx), dtype=bool)
    confirmed = np.ones(len(anchor.yx), dtype=bool)
    for layer, projected in enumerate(expected):
        dual &= correspond(anchor, even[layer], projected) >= 0
        dual &= correspond(anchor, odd[layer], projected) >= 0
        confirmed &= correspond(anchor, exact[layer], projected) >= 0
    accepted = dual if stationary else dual & eligible & ~aliases
    verified = accepted & confirmed
    return dict(
        stacked=coverage(anchor, accepted), exact=coverage(anchor, verified),
        stationary_alias_candidates=int(np.count_nonzero(aliases & dual)),
        before_motion_and_alias_filters=int(np.count_nonzero(dual)),
        source_candidates=[len(p.yx) for p in even],
        independent_candidates=[len(p.yx) for p in odd],
        individual_candidates=[len(p.yx) for p in exact],
    )
