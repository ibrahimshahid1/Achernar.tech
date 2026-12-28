"""Compare two stations with spatially anchored companion photometry."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot, log

import numpy as np

from . import companion_photometry as photo
from . import pupil_companions as legacy
from . import pupil_photometry as legacy_photo


@dataclass(frozen=True)
class Exposure:
    image: np.ndarray
    bad: np.ndarray
    radial: list[dict]
    joint: list[dict]

    @classmethod
    def measure(cls, image, bad):
        image = np.asarray(image, dtype=np.float32)
        bad = np.asarray(bad)
        if image.ndim != 2 or bad.shape != image.shape or bad.dtype != np.bool_:
            raise ValueError("Expected matching image and Boolean mask")
        bad = bad | ~np.isfinite(image)
        radial, _ = legacy.search.detect(image, bad)
        joint, _ = legacy.study.edges.detect(image, bad)
        return cls(image, bad, radial, joint)

    def supplemented(self):
        return legacy.supplement(self.radial, self.joint)


@dataclass(frozen=True)
class StationPair:
    catalogues: tuple[list[dict], list[dict]]
    excluded: tuple[set[int], set[int]]
    strict_excluded: tuple[set[int], set[int]]
    pairs: list[dict]

    def votes(self, strict=False):
        exclusions = self.strict_excluded if strict else self.excluded
        candidates = tuple(
            [row for i, row in enumerate(rows) if i not in omit]
            for rows, omit in zip(self.catalogues, exclusions, strict=True)
        )
        _, conflicts = _associations(*candidates, 3.0)
        return tuple(
            [row for i, row in enumerate(rows) if i not in omit]
            for rows, omit in zip(candidates, conflicts, strict=True)
        )


def _xy(items):
    return np.asarray([(row["x"], row["y"]) for row in items], dtype=float).reshape(-1, 2)


def _associations(left, right, distance):
    distances = np.linalg.norm(_xy(left)[:, None, :] - _xy(right)[None, :, :], axis=-1)
    near = distances <= distance
    mutual = near & (near.sum(axis=0) == 1) & (near.sum(axis=1)[:, None] == 1)
    i, j = np.nonzero(mutual)
    conflict = near & ~mutual
    return dict(zip(i.tolist(), j.tolist(), strict=True)), (
        set(np.flatnonzero(conflict.any(axis=1)).tolist()),
        set(np.flatnonzero(conflict.any(axis=0)).tolist()),
    )


def _matches(left, right, distance):
    return _associations(left, right, distance)[0]


def _partners(original, revised, joint):
    anchors = legacy.supplement([], joint)
    recovered = _matches(anchors, original, 1.5)
    partners = {}
    for i in range(0, len(anchors), 2):
        a, b = recovered.get(i), recovered.get(i + 1)
        if a is not None and b is not None and revised[a] is not original[a] and revised[b] is not original[b]:
            partners[a], partners[b] = b, a
    return partners


def symmetric_widths(exposures):
    """Change an existing width only when both stations fit the same pair."""
    original = [e.supplemented() for e in exposures]
    paired = [
        legacy_photo.paired_widths(rows, e.joint)
        for rows, e in zip(original, exposures, strict=True)
    ]
    output = tuple(list(rows) for rows in original)
    partners = [
        _partners(rows, widths, e.joint)
        for rows, widths, e in zip(original, paired, exposures, strict=True)
    ]
    forward = _matches(*original, 3.0)
    for a, b in forward.items():
        if a in partners[0] and b in partners[1] and forward.get(partners[0][a]) == partners[1][b]:
            output[0][a], output[1][b] = paired[0][a], paired[1][b]
    return output


def _positions(rows, joint):
    """Prefer a unique jointly fitted center when the same ring is supported."""
    matches = _matches(rows, joint, 2.50)
    return [
        joint[matches[i]]
        if i in matches and abs(joint[matches[i]]["r"] / row["r"] - 1.0) <= 0.12
        else row
        for i, row in enumerate(rows)
    ]


def _tracks(positions):
    forward, conflicts = _associations(*positions, 3.0)
    tracks = [(i, forward.get(i)) for i in range(len(positions[0])) if i not in conflicts[0]]
    used = set(forward.values())
    tracks.extend((None, j) for j in range(len(positions[1])) if j not in used and j not in conflicts[1])
    return tracks, conflicts


def _groups(positions, tracks):
    """Identify mutually nearest doublets and refuse chains or triples."""
    def mean_location(track):
        measured = [pos[i] for pos, i in zip(positions, track, strict=True) if i is not None]
        return tuple(np.mean([p[name] for p in measured]) for name in ("x", "y", "r"))

    locations = list(map(mean_location, tracks))
    neighbors = [
        [
            j for j, (u, v, scale) in enumerate(locations)
            if i != j and hypot(x - u, y - v) <= 1.27 * (radius + scale)
        ]
        for i, (x, y, radius) in enumerate(locations)
    ]
    for i, links in enumerate(neighbors):
        if len(links) == 1 and i < links[0] and neighbors[links[0]] == [i]:
            j = links[0]
            x, y, r = locations[i]
            u, v, s = locations[j]
            if 0.35 * max(r, s) <= hypot(x - u, y - v) <= 2.0 * max(r, s):
                yield tracks[i], tracks[j]


def _footprints(positions, pair):
    # A shared primary or companion anchors the local station translation.
    # A transferred center is only a fit hypothesis in the other image.
    i, j = next(track for track in pair if None not in track)
    left, right = positions[0][i], positions[1][j]
    dx, dy = right["x"] - left["x"], right["y"] - left["y"]
    scale = [left["r"], right["r"]]
    output = [[], []]
    for track in pair:
        for station, index in enumerate(track):
            if index is not None:
                row = positions[station][index]
                output[station].append((row["x"], row["y"], row["r"]))
            else:
                peer = positions[1 - station][track[1 - station]]
                sign = 2 * station - 1
                output[station].append((peer["x"] + sign * dx, peer["y"] + sign * dy, scale[station]))
    return output


def _flux_ratios(fits):
    before, after = [fit.profiles for fit in fits]
    return tuple(float(b.flux_adu / a.flux_adu) for a, b in zip(before, after, strict=True))


def compare(first, second):
    """Fit an observed doublet at both stations and require consistent flux.

    Both images use the same procedure with independent HFR and flux
    measurements. A missing counterpart may be measured at a transferred
    position if a shared observed member registers its candidate pair.
    """
    if first.image.shape != second.image.shape:
        raise ValueError("Both stations must share a detector grid")
    exposures = first, second
    original = tuple(e.supplemented() for e in exposures)
    output = tuple(list(rows) for rows in original)
    positions = tuple(_positions(rows, e.joint) for rows, e in zip(original, exposures, strict=True))
    noise = tuple(photo.image_noise(e.image, e.bad) for e in exposures)
    tracks, omit = _tracks(positions)
    strict_omit = tuple(set(indices) for indices in omit)
    events = []
    if any(omit):
        events.append(dict(decision="ambiguous_station_link", indices=[sorted(indices) for indices in omit]))
    for pair in _groups(positions, tracks):
        if all(None in track for track in pair):
            events.append(dict(indices=pair, decision="no_shared_anchor"))
            continue
        geometry = _footprints(positions, pair)
        fits = [
            photo.fit_pair(exposure.image, exposure.bad, sigma, centers)
            for exposure, sigma, centers in zip(exposures, noise, geometry, strict=True)
        ]
        event = dict(
            indices=pair,
            fit_reasons=[fit.reason for fit in fits],
            residual_sigma=[fit.residual_sigma for fit in fits],
            centers=geometry,
        )
        decision = "image_support"
        if all(fit.profiles is not None for fit in fits):
            event["measured_centers"] = [fit.centers for fit in fits]
            ratios = _flux_ratios(fits)
            event["flux_ratios"] = ratios
            if abs(log(ratios[0] / ratios[1])) > log(1.30) or max(abs(log(r)) for r in ratios) > log(1.45):
                decision = "flux_disagreement"
            else:
                decision = "accepted"
        event["decision"] = decision
        events.append(event)
        for component, track in enumerate(pair):
            # Fallback is limited to observations measured by the same
            # detector at both stations. Flux disagreement removes both
            # stations from the change vote, even in the fallback policy.
            existing = [
                None if index is None else original[s][index]
                for s, index in enumerate(track)
            ]
            same_method = all(row is not None for row in existing) and (
                all(row.get("group") == 2 for row in existing)
                or all(row.get("group") != 2 for row in existing)
            )
            for station, index in enumerate(track):
                if decision == "accepted":
                    x, y, r = fits[station].centers[component]
                    profile = fits[station].profiles[component]
                    row = dict(
                        x=x, y=y, r=r, hfr_px=profile.hfr_px,
                        flux_adu=profile.flux_adu, crest_snr=profile.crest_snr,
                        transferred=index is None,
                    )
                    if index is None:
                        output[station].append(row)
                    else:
                        output[station][index] = row
                elif index is not None:
                    strict_omit[station].add(index)
                    if decision == "flux_disagreement" or not same_method:
                        omit[station].add(index)
    return StationPair(output, omit, strict_omit, events)
