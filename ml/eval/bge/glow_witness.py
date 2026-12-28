"""Opt-in corroboration of broad pupil motion with independent positions."""

from dataclasses import dataclass
from math import hypot, isfinite


REFERENCE_IDS = ("A", "B", "C", "D", "E")
POSITION_ERROR_PX = 0.20
PUPIL_ALLOWANCE_PX = 0.50
POINTING_BOUND_PX = 2.50

Point = tuple[float, float]
Catalog = dict[str, Point]


@dataclass(frozen=True)
class Witness:
    reason: str
    lower_xy: Point | None = None
    upper_xy: Point | None = None

    @property
    def accepted(self):
        return self.reason == "corroborated"


def _finite_point(point):
    return (
        isinstance(point, (list, tuple))
        and len(point) == 2
        and all(isinstance(value, (int, float)) and not isinstance(value, bool)
                and isfinite(value) for value in point)
    )


def corroborate(first: Catalog | None, second: Catalog | None, *,
                external_xy: Point, pupil_xy: Point, pupil_refined: bool) -> Witness:
    """Require bounded guide residuals and agreement with frozen pupil motion."""
    if first is None or second is None:
        return Witness("missing_witness")
    expected = set(REFERENCE_IDS)
    for catalog in (first, second):
        if not isinstance(catalog, dict) or set(catalog) != expected:
            return Witness("reference_inventory")
        points = catalog.values()
        if not all(map(_finite_point, points)) or len({tuple(p) for p in points}) != len(expected):
            return Witness("invalid_reference_position")
    if not _finite_point(external_xy) or not _finite_point(pupil_xy):
        return Witness("invalid_motion")

    offsets = [tuple(b - a for a, b in zip(first[key], second[key])) for key in REFERENCE_IDS]
    if not all(map(_finite_point, offsets)):
        return Witness("invalid_reference_position")
    displacement_error = 2 * POSITION_ERROR_PX
    axes = tuple(zip(*offsets))
    lower = tuple(max(axis) - displacement_error for axis in axes)
    upper = tuple(min(axis) + displacement_error for axis in axes)
    if any(lo > hi for lo, hi in zip(lower, upper)):
        return Witness("inconsistent_reference_residuals")

    farthest = [max(abs(lo - origin), abs(hi - origin))
                for lo, hi, origin in zip(lower, upper, external_xy)]
    if hypot(*farthest) > POINTING_BOUND_PX:
        return Witness("witness_outside_pointing_bound", lower, upper)
    if hypot(*(p - q for p, q in zip(pupil_xy, external_xy))) > POINTING_BOUND_PX:
        return Witness("pupil_outside_pointing_bound", lower, upper)
    if not pupil_refined:
        return Witness("pupil_motion_unmeasured", lower, upper)
    if any(not lo - PUPIL_ALLOWANCE_PX <= p <= hi + PUPIL_ALLOWANCE_PX
           for p, lo, hi in zip(pupil_xy, lower, upper)):
        return Witness("pupil_disagreement", lower, upper)
    return Witness("corroborated", lower, upper)
