"""Measure a coded entrance-pupil response without assigning a source identity."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite

import numpy as np

OPEN_SECTORS = (0, 1, 2, 5, 8, 9)
SEQUENCE = ("A", "B", "B", "A")
MIN_SECTORS_PER_STATE = 4
MAX_GAP_S = 4.0
MAX_BRACKET_S = 12.0
MIN_OPEN_SNR = 6.0
MIN_SECTOR_COVERAGE = 0.55
MIN_REFERENCE_RESPONSE = 0.58
MAX_REFERENCE_SPREAD = 0.18
MAX_STATE_VARIATION = 0.23
RESPONSE_FRACTION = (0.68, 1.28)
# The sample count for the sector-median uncertainty is discounted for
# neighboring pixels. This is a conservative proxy, not a calibrated interval.
PIXELS_PER_INDEPENDENT_SAMPLE = 4.0


@dataclass(frozen=True)
class Pupil:
    x: float
    y: float
    radius: float


@dataclass(frozen=True)
class Alignment:
    angle_rad: float
    handedness: int


@dataclass(frozen=True)
class Frame:
    state: str
    midpoint_s: float
    image: np.ndarray
    excluded: np.ndarray
    exposure_s: float
    gain_setting: int


@dataclass(frozen=True)
class Response:
    # Both arrays use the expected sign, so real modulation is positive in both.
    a_sectors: tuple[float, ...]
    b_sectors: tuple[float, ...]
    state_variation: float

    @property
    def amplitude(self) -> float:
        return float((np.median(self.a_sectors) + np.median(self.b_sectors)) / 2.0)


@dataclass(frozen=True)
class Assessment:
    reason: str
    target: Response | None = None
    references: tuple[Response, ...] = ()
    relative_response: float | None = None

    @property
    def optical_response(self) -> bool:
        return self.reason == "coded_pupil_response"

    @property
    def stellar_identity(self) -> None:
        """A mask-responsive ghost can share all inputs with a real star."""
        return None


def _valid_frame(frame, shape):
    return (
        isinstance(frame, Frame)
        and isinstance(frame.image, np.ndarray)
        and isinstance(frame.excluded, np.ndarray)
        and frame.image.shape == shape
        and frame.image.dtype.kind in "fiu"
        and frame.excluded.shape == shape
        and frame.excluded.dtype == np.bool_
        and _finite_number(frame.midpoint_s)
        and _finite_number(frame.exposure_s)
        and frame.exposure_s > 0.0
        and _finite_number(frame.gain_setting)
        and frame.gain_setting > 0
    )


def _finite_number(value):
    return (
        isinstance(value, (float, int, np.floating, np.integer))
        and not isinstance(value, bool)
        and isfinite(value)
    )


def _valid_pupil(p):
    return (
        isinstance(p, Pupil) and all(map(_finite_number, (p.x, p.y, p.radius))) and 24.0 <= p.radius <= 60.0
    )


def _local_levels(images, usable, x, y, collar):
    # The affine/quadratic sky fit comes entirely from outside the pupil.
    samples = usable & collar
    if np.count_nonzero(samples) < 0.55 * np.count_nonzero(collar):
        return None
    design = np.stack((np.ones_like(x), x, y, x * x, x * y, y * y), axis=-1)
    fit, _, rank, _ = np.linalg.lstsq(design[samples], images[:, samples].T, rcond=None)
    if rank != design.shape[-1]:
        return None
    centered = images - np.moveaxis(design @ fit, -1, 0)
    scatters = 1.4826 * np.median(np.abs(centered[:, samples]), axis=1)
    return centered, scatters


def _measure(frames, pupil, alignment, saturation_adu, weight):
    x, y, r = pupil.x, pupil.y, pupil.radius
    reach = 1.40 * r
    x0, y0 = int(np.floor(x - reach)), int(np.floor(y - reach))
    x1, y1 = int(np.ceil(x + reach)) + 1, int(np.ceil(y + reach)) + 1
    h, w = frames[0].image.shape
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        return None
    patch = np.s_[y0:y1, x0:x1]
    images = np.asarray([frame.image[patch] for frame in frames], dtype=np.float64)
    usable = ~np.logical_or.reduce([frame.excluded[patch] for frame in frames]) & np.all(
        np.isfinite(images) & (images >= 0.0) & (images < saturation_adu), axis=0
    )
    images = np.where(usable, images, 0.0)
    yy, xx = np.mgrid[patch]
    xx, yy = (xx - x) / r, (yy - y) / r
    radius = np.hypot(xx, yy)
    angle = alignment.handedness * (np.arctan2(yy, xx) - alignment.angle_rad)
    sector = np.mod(angle * (6.0 / np.pi), 12.0)
    integer_sector = sector.astype(int)
    # Discard the corners of the sectors, where blurred mask boundaries and
    # small coordinate errors most affect the response.
    center = np.abs(sector - integer_sector - 0.5) <= 0.31
    interior = (radius >= 0.51) & (radius <= 0.85) & center
    local = _local_levels(images, usable, xx, yy, (radius >= 1.14) & (radius <= 1.37))
    if local is None:
        return None
    (open_level, a1, b1, b2, a2), scatters = local
    contrast = (1.0 - weight) * a1 + weight * a2 - 0.5 * (b1 + b2)
    values = {True: [], False: []}
    changes = []
    for index in range(12):
        area = interior & (integer_sector == index)
        supported = area & usable
        count = np.count_nonzero(supported)
        if count < max(16, MIN_SECTOR_COVERAGE * np.count_nonzero(area)):
            continue
        level = float(np.median(open_level[supported]))
        effective_samples = count / PIXELS_PER_INDEPENDENT_SAMPLE
        noise = 1.253 * float(max(scatters)) / np.sqrt(effective_samples)
        if level <= MIN_OPEN_SNR * noise or noise <= 0.0:
            continue
        in_a = index in OPEN_SECTORS
        sign = 1.0 if in_a else -1.0
        values[in_a].append(sign * float(np.median(contrast[supported])) / level)
        same_state_change = max(
            abs(np.median(a1[supported] - a2[supported])), abs(np.median(b1[supported] - b2[supported]))
        )
        changes.append(float(same_state_change) / level)
    if any(len(responses) < MIN_SECTORS_PER_STATE for responses in values.values()):
        return None
    return Response(tuple(values[True]), tuple(values[False]), float(np.median(changes)))


def _matches_pattern(response, lower, upper):
    # Allow one outlying sector per state. The median must also support each
    # polarity, so a scalar intensity change cannot verify a pupil.
    for values in (response.a_sectors, response.b_sectors):
        if sum(lower <= value <= upper for value in values) < len(values) - 1:
            return False
        if not lower <= np.median(values) <= upper:
            return False
    return True


def assess(open_frame, coded_frames, target, references, *, alignment, saturation_adu):
    """Return candidate-level optical evidence from observed data and metadata.

    Uses a fixed frame geometry, linear ADU, verified mask states and an
    externally calibrated mask orientation. Three independently identified
    reference stars must come from disjoint parts of the same images. Caller
    owns those acquisition guarantees. This routine has no stellar truth,
    source flux, motion, focus command, upstream score or scene ID input.
    """
    if (
        open_frame is None
        or coded_frames is None
        or len(coded_frames) != len(SEQUENCE)
        or any(frame is None for frame in coded_frames)
    ):
        return Assessment("missing_exposure")
    frames = (open_frame, *coded_frames)
    shape = getattr(getattr(open_frame, "image", None), "shape", ())
    if len(shape) != 2 or not all(_valid_frame(frame, shape) for frame in frames):
        return Assessment("invalid_exposure")
    if tuple(frame.state for frame in frames) != ("open", *SEQUENCE):
        return Assessment("invalid_mask_sequence")
    settings = (open_frame.exposure_s, open_frame.gain_setting)
    if any((frame.exposure_s, frame.gain_setting) != settings for frame in frames):
        return Assessment("exposure_settings_changed")
    times = np.asarray([frame.midpoint_s for frame in frames], dtype=np.float64)
    gaps = np.diff(times)
    if (
        np.any(gaps < open_frame.exposure_s)
        or np.any(gaps > MAX_GAP_S)
        or times[-1] - times[1] > MAX_BRACKET_S
    ):
        return Assessment("invalid_exposure_timing")
    if (
        not isinstance(alignment, Alignment)
        or not _finite_number(alignment.angle_rad)
        or not _finite_number(alignment.handedness)
        or alignment.handedness not in (-1, 1)
        or not _finite_number(saturation_adu)
        or saturation_adu <= 0.0
    ):
        return Assessment("invalid_calibration")
    if references is None or len(references) != 3 or not all(_valid_pupil(p) for p in (target, *references)):
        return Assessment("invalid_pupil_inventory")
    pupils = (target, *references)
    for index, p in enumerate(pupils):
        if any(hypot(p.x - q.x, p.y - q.y) <= 1.40 * (p.radius + q.radius) for q in pupils[:index]):
            return Assessment("overlapping_pupil_support")

    # Interpolate bracketing A frames to the mean B timestamp, exactly
    # canceling any spatially varying additive drift linear in time.
    weight = (float(np.mean(times[2:4])) - times[1]) / (times[4] - times[1])
    measured = tuple(_measure(frames, p, alignment, saturation_adu, weight) for p in references)
    if any(value is None for value in measured):
        return Assessment("insufficient_reference_support")
    if any(value.state_variation > MAX_STATE_VARIATION for value in measured):
        return Assessment("reference_changed_between_repeats", references=measured)
    if not all(_matches_pattern(value, MIN_REFERENCE_RESPONSE, 1.30) for value in measured):
        return Assessment("reference_pattern_disagrees", references=measured)
    amplitudes = [value.amplitude for value in measured]
    if max(amplitudes) - min(amplitudes) > MAX_REFERENCE_SPREAD:
        return Assessment("reference_response_disagrees", references=measured)
    reference = float(np.median(amplitudes))

    observed = _measure(frames, target, alignment, saturation_adu, weight)
    if observed is None:
        return Assessment("insufficient_target_support", references=measured)
    relative = observed.amplitude / reference
    if observed.state_variation > MAX_STATE_VARIATION:
        reason = "target_changed_between_repeats"
    elif _matches_pattern(observed, *(ratio * reference for ratio in RESPONSE_FRACTION)):
        reason = "coded_pupil_response"
    elif (
        max(np.median(np.abs(observed.a_sectors)), np.median(np.abs(observed.b_sectors))) <= 0.22 * reference
    ):
        reason = "no_measured_pupil_response"
    else:
        reason = "ambiguous_pupil_response"
    return Assessment(reason, observed, measured, relative)
