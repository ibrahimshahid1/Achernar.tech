"""Test broad-pupil associations against an independent compact-star image.

This is an offline position check. A supported match can also be produced by a
ghost coincident with a catalog entry, so it does not certify optical identity.
"""

from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy import ndimage, spatial

TARGET_EXCLUSION_PX = 32.0
MIN_BASELINE_PX = 55.0
MAX_SHIFT_FROM_PRIOR_PX = 2.5
MAX_ROTATION_RAD = 0.008
MAX_SCALE_CHANGE = 0.004
FIT_RESIDUAL_PX = 0.90
HOLDOUT_RESIDUAL_PX = 1.05
MAX_TARGET_DISTANCE_PX = 2.0
NEIGHBOR_GUARD_PX = 5.0
MIN_FIT_ANCHORS = 4
MIN_HOLDOUT_ANCHORS = 2


@dataclass(frozen=True)
class Registration:
    reason: str
    center: tuple[float, float]
    parameters: tuple[float, ...] | None = None
    training_count: int = 0
    holdout_count: int = 0
    max_holdout_error_px: float | None = None

    def projected(self, points):
        if self.parameters is None:
            raise ValueError("No verified registration")
        return _project(np.asarray(points), self.center, self.parameters)


@dataclass(frozen=True)
class Decision:
    reason: str
    registration: tuple[Registration, ...] = ()
    match: tuple[int, ...] = ()
    distances_px: tuple[float, ...] = ()

    @property
    def accepted(self):
        return self.reason == "catalog_position_corroborated"


def detect_sharp(image, bad):
    """Measure compact peaks from linear pixels using local background."""
    data = np.asarray(image, dtype=float)
    invalid = np.asarray(bad, dtype=bool) | ~np.isfinite(data)
    if data.ndim != 2 or invalid.shape != data.shape or not (~invalid).any():
        raise ValueError("Expected a 2-D image with usable pixels")
    safe = np.where(invalid, np.median(data[~invalid]), data)
    response = ndimage.gaussian_filter(safe, 1.1) - ndimage.gaussian_filter(safe, 5.0)
    interior = ~ndimage.maximum_filter(invalid, 13, mode="constant", cval=True)
    if not interior.any():
        return np.empty((0, 2))
    noise = float(np.median(np.abs(response[interior] - np.median(response[interior]))) / 0.67449)
    if noise <= 0:
        return np.empty((0, 2))
    peaks = interior & (response >= 6 * noise) & (response == ndimage.maximum_filter(response, 5))
    dy, dx = np.mgrid[-5:6, -5:6]
    r2 = dx**2 + dy**2
    core = r2 <= 12.25
    sky = r2 >= 16
    found = []
    for y, x in zip(*np.nonzero(peaks), strict=True):
        pixels = safe[y - 5 : y + 6, x - 5 : x + 6]
        weights = np.maximum(pixels - np.median(pixels[sky]), 0.0) * core
        total = weights.sum()
        if total <= 0:
            continue
        offset = np.array([(dx * weights).sum(), (dy * weights).sum()]) / total
        scatter = (weights * ((dx - offset[0]) ** 2 + (dy - offset[1]) ** 2)).sum() / total
        if np.linalg.norm(offset) <= 1.15 and 0.72 <= np.sqrt(scatter / 2) <= 1.85:
            found.append((x + offset[0], y + offset[1]))
    return np.asarray(found, dtype=float).reshape(-1, 2)


def _project(points, center, params):
    a, b, dx, dy = params
    shifted = points - center
    transform = np.array([[a, -b], [b, a]])
    return shifted @ transform.T + center + [dx, dy]


def _fit(reference, science, center):
    ref = (reference - center).view(np.complex128).ravel()
    obs = (science - center).view(np.complex128).ravel()
    centered = ref - ref.mean()
    factor = np.vdot(centered, obs - obs.mean()) / np.vdot(centered, centered)
    shift = obs.mean() - factor * ref.mean()
    return float(factor.real), float(factor.imag), float(shift.real), float(shift.imag)


def _plausible(params, prior):
    a, b, dx, dy = params
    return (
        np.linalg.norm(np.array([dx, dy]) - prior) <= MAX_SHIFT_FROM_PRIOR_PX
        and abs(np.arctan2(b, a)) <= MAX_ROTATION_RAD
        and abs(np.hypot(a, b) - 1) <= MAX_SCALE_CHANGE
    )


def _links(reference, science, prior, exclude_at, center):
    """Bound displacement under every allowed similarity, including rotation.

    At radius r, a scaled rotation moves an anchor by r times the magnitude
    of the complex scale-rotation factor minus one. Translation uncertainty
    and the maximum admissible fit or validation error add to that bound.
    """
    predicted = reference + prior
    keep_ref = np.linalg.norm(predicted - exclude_at, axis=1) > TARGET_EXCLUSION_PX
    keep_science = np.linalg.norm(science - exclude_at, axis=1) > TARGET_EXCLUSION_PX
    a, b = reference[keep_ref], science[keep_science]
    distance = np.linalg.norm(a[:, None, :] + prior - b[None, :, :], axis=2)
    maximum = 1.0 + MAX_SCALE_CHANGE
    factor = np.hypot(MAX_SCALE_CHANGE, 2 * np.sqrt(maximum) * np.sin(MAX_ROTATION_RAD / 2))
    envelope = (
        MAX_SHIFT_FROM_PRIOR_PX
        + max(FIT_RESIDUAL_PX, HOLDOUT_RESIDUAL_PX)
        + factor * np.linalg.norm(a - center, axis=1)
    )
    near = distance <= envelope[:, None]
    unique = near & (near.sum(0) == 1) & (near.sum(1)[:, None] == 1)
    i, j = unique.nonzero()
    return a[i], b[j]


def register(reference, science, *, prior, center, exclude_at):
    """Fit on other stars and verify on disjoint spatially distributed links."""
    a, b = _links(reference, science, np.asarray(prior), exclude_at, center)
    if len(a) < MIN_FIT_ANCHORS + MIN_HOLDOUT_ANCHORS:
        return Registration("insufficient_other_anchors", center)
    order = np.lexsort((a[:, 0], a[:, 1]))
    held = order[1::3]
    use = np.delete(order, np.s_[1::3])
    if len(held) < MIN_HOLDOUT_ANCHORS or len(use) < MIN_FIT_ANCHORS:
        return Registration(
            "insufficient_anchor_split", center, training_count=len(use), holdout_count=len(held)
        )

    best = None
    for i, j in combinations(use, 2):
        if np.linalg.norm(a[i] - a[j]) < MIN_BASELINE_PX:
            continue
        pair = [i, j]
        fit = _fit(a[pair], b[pair], center)
        if not _plausible(fit, prior):
            continue
        residual = np.linalg.norm(_project(a[use], center, fit) - b[use], axis=1)
        keep = use[residual <= FIT_RESIDUAL_PX]
        rank = len(keep), -float(np.sum(residual[residual <= FIT_RESIDUAL_PX]))
        if len(keep) >= MIN_FIT_ANCHORS and (best is None or rank > best[0]):
            best = rank, keep
    if best is None:
        return Registration("no_bounded_consensus", center, training_count=len(use), holdout_count=len(held))
    keep = best[1]
    fit = _fit(a[keep], b[keep], center)
    held_error = np.linalg.norm(_project(a[held], center, fit) - b[held], axis=1)
    train_error = np.linalg.norm(_project(a[keep], center, fit) - b[keep], axis=1)
    maximum = float(held_error.max())
    if not _plausible(fit, prior) or train_error.max() > FIT_RESIDUAL_PX:
        return Registration(
            "incoherent_anchor_fit",
            center,
            training_count=len(keep),
            holdout_count=len(held),
            max_holdout_error_px=maximum,
        )
    if maximum > HOLDOUT_RESIDUAL_PX:
        return Registration(
            "heldout_anchor_disagreement",
            center,
            training_count=len(keep),
            holdout_count=len(held),
            max_holdout_error_px=maximum,
        )
    projected = _project(a[np.concatenate([keep, held])], center, fit)
    if not inside_footprint(projected, np.asarray(exclude_at)):
        return Registration(
            "target_outside_anchor_footprint",
            center,
            training_count=len(keep),
            holdout_count=len(held),
            max_holdout_error_px=maximum,
        )
    return Registration("registered", center, fit, len(keep), len(held), maximum)


def inside_footprint(points, target):
    """Require strict two-dimensional support in the fitted science frame."""
    if len(points) < 3 or not np.isfinite(points).all() or not np.isfinite(target).all():
        return False
    try:
        planes = spatial.ConvexHull(points).equations
    except spatial.QhullError:
        return False
    # Outward normals are unit vectors. Leave a held-out error allowance
    # inside every edge so an uncertain match cannot justify extrapolation.
    return bool(np.all(planes[:, :2] @ target + planes[:, 2] < -HOLDOUT_RESIDUAL_PX))


def corroborate(reference, science, candidates, priors, center):
    """Support the same unique compact entry at each observed candidate epoch."""
    registrations, matches, distances = [], [], []
    if not len(reference):
        return Decision("missing_sharp_catalog")
    if candidates[-1] is None:
        raise ValueError("An observed second-exposure candidate is required")
    for catalog, candidate, prior in zip(science, candidates, priors, strict=True):
        exclude_at = (
            np.asarray(candidates[-1]) + np.asarray(prior) - priors[-1]
            if candidate is None
            else np.asarray(candidate)
        )
        solution = register(reference, catalog, prior=prior, center=center, exclude_at=exclude_at)
        registrations.append(solution)
        if solution.parameters is None:
            return Decision(solution.reason, tuple(registrations), tuple(matches), tuple(distances))
        if candidate is None:
            continue
        distance = np.linalg.norm(solution.projected(reference) - candidate, axis=1)
        i = int(np.argmin(distance))
        distances.append(float(distance[i]))
        if distance[i] > MAX_TARGET_DISTANCE_PX:
            return Decision("no_compact_match", tuple(registrations), tuple(matches), tuple(distances))
        if np.count_nonzero(distance <= NEIGHBOR_GUARD_PX) != 1:
            return Decision("ambiguous_compact_match", tuple(registrations), tuple(matches), tuple(distances))
        matches.append(i)
    if len(set(matches)) != 1:
        return Decision("compact_identity_disagrees", tuple(registrations), tuple(matches), tuple(distances))
    return Decision("catalog_position_corroborated", tuple(registrations), tuple(matches), tuple(distances))
