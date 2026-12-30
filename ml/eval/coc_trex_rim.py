"""Research-only peripheral TREx shift diagnostic with illumination controls."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage, signal

from ml.eval import coc_trex_alignment as native

NARROW_SIGMA = 2.
WIDE_SIGMA = 5.
FILTER_RADIUS = 13
FILTER_HALO = int(np.ceil(np.sqrt(2) * (FILTER_RADIUS + 1)))
SEARCH_HALO = int(np.ceil(np.sqrt(2) * native.MAX_SHIFT))
MIN_STRUCTURE_DN = .5
MIN_CHANGE_DN = .25
MIN_CHANGE_CORRELATION = .5
MAX_CLIPPED_FRACTION = .05
SECTORS = np.floor(native.ANGLE * 4 / np.pi).astype(int)


@dataclass
class Exposure:
    structure: np.ndarray
    clipped: np.ndarray


def prepare(luma):
    """Keep extended texture while suppressing pixels and smooth illumination."""
    if luma.shape != (native.SIDE, native.SIDE) or not np.isfinite(luma).all():
        raise ValueError("Expected finite native luma")
    median = ndimage.median_filter(np.asarray(luma, dtype=np.float32), size=3)
    detail = ndimage.gaussian_filter(median, NARROW_SIGMA, radius=FILTER_RADIUS)
    detail -= ndimage.gaussian_filter(median, WIDE_SIGMA, radius=FILTER_RADIUS)
    clipped = ndimage.maximum_filter((luma <= 1.) | (luma >= 254.),
                                     size=2 * native.MAX_SHIFT + 1)
    return Exposure(detail, clipped)


@dataclass
class Sector:
    index: int
    inner: tuple[slice, slice]
    search: tuple[slice, slice]
    mask: np.ndarray

    def sample(self, field):
        return field[self.inner][self.mask]

    def usable(self, exposure):
        return np.mean(self.sample(exposure.clipped)) <= MAX_CLIPPED_FRACTION


@dataclass
class LightResponse:
    signature: np.ndarray
    stats: dict


def sectors(geometry):
    """Use calibrated horizon rays beyond the full stencil of any core pixel."""
    halo = FILTER_RADIUS + 1 + native.MAX_SHIFT
    separate = ((native.R > native.RADIUS + 1 + FILTER_HALO + SEARCH_HALO)
                & (native.Y >= halo) & (native.Y < native.SIDE - halo)
                & (native.X >= halo) & (native.X < native.SIDE - halo))
    result = []
    for region in geometry.rim:
        sampleable = (region.selection & separate[region.inner])
        for index in (2 * region.quadrant, 2 * region.quadrant + 1):
            used = sampleable & (SECTORS[region.inner] == index)
            if np.count_nonzero(used) >= 100:
                result.append(Sector(index, region.inner, region.search, used))
    return result


def centered(values):
    return values - values.mean()


def correlation(a, b):
    a, b = centered(a), centered(b)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denom) if denom > 0 else 0.


def enroll(regions, plates):
    """Find scene-like texture repeated in two sets of calibration exposures.

    The raw difference rejects an unchanged additive pattern. Residualizing the
    later plate against a single global gain also challenges gain-scaled copies
    of the fixed pattern. Geometry and multiscale preprocessing alone cannot
    distinguish all extended optical structure from structured detector gain.
    """
    if len(plates) != 2 or any(len(pair) != 2 for pair in plates):
        raise ValueError("Expected two disjoint calibration groups at two epochs")
    eligible = [region for region in regions if all(region.usable(p) for pair in plates for p in pair)]
    if not eligible:
        return {}
    fields = [{region.index: [centered(region.sample(p.structure)) for p in pair]
               for region in eligible} for pair in plates]
    gains = []
    for group in fields:
        first = np.concatenate([old for old, _ in group.values()])
        second = np.concatenate([new for _, new in group.values()])
        power = first @ first
        gain = second @ first / power if power > 0 else 0.
        gains.append(gain)
    if not all(.5 <= gain <= 2. for gain in gains):
        return {}

    qualified = {}
    for region in eligible:
        early, late = zip(*(group[region.index] for group in fields), strict=True)
        raw = [b - a for a, b in zip(early, late, strict=True)]
        adjusted = [b - gain * a for a, b, gain in zip(early, late, gains, strict=True)]
        if (min(np.std(x) for x in (*early, *late)) < MIN_STRUCTURE_DN
                or min(np.std(x) for x in (*raw, *adjusted)) < MIN_CHANGE_DN
                or min(correlation(a, b) for a, b in zip(early, late, strict=True)) < native.RIM_CORRELATION
                or min(correlation(*raw), correlation(*adjusted)) < native.RIM_CORRELATION):
            continue
        direction = [correlation(a, change) for a, change in zip(early, adjusted, strict=True)]
        if min(abs(c) for c in direction) >= MIN_CHANGE_CORRELATION and direction[0] * direction[1] > 0:
            qualified[region.index] = LightResponse(
                np.sign(direction[0]) * np.mean([x / np.std(x) for x in adjusted], axis=0),
                dict(
                    texture_dn=float(min(np.std(x) for x in (*early, *late))),
                    changed_dn=float(min(np.std(x) for x in adjusted)),
                    change_coherence=correlation(*adjusted),
                ),
            )
    return qualified


def register(region, sample, current, min_correlation):
    """Match a compiled sector signature against one native exposure."""
    std = np.std(sample)
    if std < MIN_STRUCTURE_DN:
        return None
    template = np.zeros(region.mask.shape, dtype=np.float32)
    template[region.mask] = sample
    mask = region.mask.astype(np.float32)
    candidate = current.structure[region.search]
    count = sample.size
    mean = signal.correlate(candidate, mask, mode="valid") / count
    variance = np.maximum(signal.correlate(candidate**2, mask, mode="valid") / count - mean**2, 0)
    cov = signal.correlate(candidate, template, mode="valid") / count
    scores = np.divide(cov, std * np.sqrt(variance), out=np.full_like(cov, -1),
                       where=variance >= MIN_STRUCTURE_DN**2)
    iy, ix = np.unravel_index(np.argmax(scores), scores.shape)
    if not (0 < iy < scores.shape[0] - 1 and 0 < ix < scores.shape[1] - 1):
        return None
    peak = scores[iy, ix]
    # Compete against another displacement about two optical resolution elements
    # away. Closer samples form the local peak of the deliberately blurred field.
    nearby = 2 * NARROW_SIGMA
    y, x = np.indices(scores.shape)
    alternatives = scores[(y - iy)**2 + (x - ix)**2 > nearby**2]
    if peak < min_correlation or peak - alternatives.max() < native.RIM_PEAK_GAP:
        return None
    return dict(sector=region.index, shift_yx=[int(iy) - native.MAX_SHIFT, int(ix) - native.MAX_SHIFT],
                correlation=float(peak))


def consensus(votes):
    if len(votes) < 4:
        return None
    shifts = np.array([v["shift_yx"] for v in votes])
    quadrants = np.array([v["sector"] // 2 for v in votes])
    groups = []
    for shift in np.unique(shifts, axis=0):
        agreeing = np.max(np.abs(shifts - shift), axis=1) <= 1
        if np.count_nonzero(agreeing) >= 4 and len(np.unique(quadrants[agreeing])) >= 3:
            groups.append(shifts[agreeing])
    if not groups:
        return None
    best = max(groups, key=len)
    if 2 * len(best) <= len(votes):
        return None
    estimate = np.median(best, axis=0)
    if any(len(group) == len(best) and np.max(np.abs(np.median(group, axis=0) - estimate)) > 1
           for group in groups):
        return None
    return estimate


def compare(current, previous, regions, enrolled):
    forward, backward, linked_forward, linked_backward = [], [], [], []
    for region in regions:
        if not region.usable(current) or not region.usable(previous):
            continue
        template = centered(region.sample(previous.structure))
        sample = centered(region.sample(current.structure))
        prediction = register(region, template, current, native.RIM_CORRELATION)
        reverse = register(region, sample, previous, native.RIM_CORRELATION)
        if (prediction is None or reverse is None
                or np.max(np.abs(np.add(prediction["shift_yx"], reverse["shift_yx"]))) > 1):
            continue
        forward.append(prediction)
        backward.append(reverse)
        if region.index in enrolled:
            signature = enrolled[region.index].signature
            a = register(region, signature, previous, MIN_CHANGE_CORRELATION)
            b = register(region, signature, current, MIN_CHANGE_CORRELATION)
            if a is not None and b is not None:
                calibrated_delta = np.subtract(b["shift_yx"], a["shift_yx"])
                if (np.max(np.abs(calibrated_delta - prediction["shift_yx"])) <= 1
                        and np.max(np.abs(calibrated_delta + reverse["shift_yx"])) <= 1):
                    linked_forward.append(prediction)
                    linked_backward.append(reverse)

    def reciprocal(a, b):
        shift, reverse = consensus(a), consensus(b)
        if shift is None or reverse is None or np.max(np.abs(shift + reverse)) > 1:
            return None
        return ((shift - reverse) / 2).tolist()

    morphology = reciprocal(forward, backward)
    candidate = reciprocal(linked_forward, linked_backward)
    if (candidate is not None
            and (morphology is None or np.linalg.norm(np.subtract(candidate, morphology)) > 1.25)):
        candidate = None
    reason = "insufficient_peripheral_texture" if morphology is None else "insufficient_light_response"
    if candidate is not None:
        reason = "candidate_fixed_periphery"
    return dict(candidate_shift_yx=candidate, morphology_shift_yx=morphology,
                reason=reason, reciprocal_sectors=len(forward), enrolled_votes=sum(
                    v["sector"] in enrolled for v in forward
                ), linked_votes=len(linked_forward))
