"""Research-only native TREx alignment from disjoint rim and celestial evidence."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage, signal
from scipy.spatial import cKDTree

SIDE = 480
RADIUS = 180
SIDEREAL_DAY = 86164.0905
MAX_SHIFT = 8
RIM_ELEVATION = (-5., 8.)
RIM_CORRELATION = .72
RIM_PEAK_GAP = .035
RIM_MIN_DN = 1.
MAX_POINT_ERROR = .95
MIN_STARS = 6
MAX_ZERO_SHIFT = .8
Y, X = np.indices((SIDE, SIDE))
CENTER = (SIDE - 1) / 2
R = np.hypot(X - CENTER, Y - CENTER)
ANGLE = np.mod(np.arctan2(Y - CENTER, X - CENTER), 2 * np.pi)
DISK = R <= RADIUS - 4
STENCIL = np.arange(-2, 3)
OFFSETS = np.stack(np.meshgrid(STENCIL, STENCIL, indexing="ij"), axis=-1)[
    np.hypot(STENCIL[:, None], STENCIL) <= 2.5
]
GRID = np.stack(np.meshgrid(np.arange(-MAX_SHIFT, MAX_SHIFT + 1),
                            np.arange(-MAX_SHIFT, MAX_SHIFT + 1), indexing="ij"), axis=-1).reshape(-1, 2)


def unit_vectors(elevation, azimuth):
    """Convert degrees to local right-handed east/north/up unit vectors."""
    el, az = np.deg2rad(elevation), np.deg2rad(azimuth)
    return np.stack((np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)), axis=-1)


@dataclass
class RimRegion:
    quadrant: int
    selection: np.ndarray
    inner: tuple[slice, slice]
    search: tuple[slice, slice]

    def vote(self, current, previous):
        sample = previous[self.inner][self.selection]
        count = sample.size
        std = np.std(sample)
        if std < RIM_MIN_DN:
            return None
        template = np.zeros(self.selection.shape, dtype=np.float32)
        template[self.selection] = sample - sample.mean()
        candidate = current[self.search]
        mask = self.selection.astype(np.float32)
        sums = signal.correlate(candidate, mask, mode="valid")
        squares = signal.correlate(candidate**2, mask, mode="valid")
        variance = np.maximum(squares / count - (sums / count)**2, 0)
        cov = signal.correlate(candidate, template, mode="valid") / count
        score = np.divide(cov, std * np.sqrt(variance), out=np.full_like(cov, -1),
                          where=variance >= RIM_MIN_DN**2)
        iy, ix = np.unravel_index(np.argmax(score), score.shape)
        peak = score[iy, ix]
        score[max(0, iy - 1):iy + 2, max(0, ix - 1):ix + 2] = -1
        if peak < RIM_CORRELATION or peak - score.max() < RIM_PEAK_GAP:
            return None
        return self.quadrant, (int(iy) - MAX_SHIFT, int(ix) - MAX_SHIFT), float(peak)


class Geometry:
    def __init__(self, elevation, azimuth, ignore, latitude):
        if any(a.shape != (SIDE, SIDE) for a in (elevation, azimuth, ignore)):
            raise ValueError("Expected calibrated native crop")
        if not np.isfinite(latitude) or abs(latitude) > 90:
            raise ValueError("Invalid station latitude")
        self.directions = unit_vectors(elevation, azimuth)
        phi = np.deg2rad(latitude)
        self.pole = np.array([0., np.cos(phi), np.sin(phi)])
        valid = (np.isfinite(elevation) & np.isfinite(azimuth) & (np.abs(elevation) <= 90)
                 & (azimuth >= 0) & (azimuth < 360) & ~ignore.astype(bool))
        self.core = DISK & valid & (elevation >= 10)
        safe = ndimage.binary_erosion(self.core, iterations=3)
        self.rows, self.columns = np.where(safe)
        if self.rows.size < 4096:
            raise ValueError("Insufficient calibrated central aperture")
        self.tree = cKDTree(self.directions[self.rows, self.columns])
        rim = (valid & (elevation >= RIM_ELEVATION[0]) & (elevation <= RIM_ELEVATION[1])
               & (R >= RADIUS + MAX_SHIFT) & (Y >= MAX_SHIFT) & (X >= MAX_SHIFT)
               & (Y < SIDE - MAX_SHIFT) & (X < SIDE - MAX_SHIFT))
        self.rim = []
        for sector in range(8):
            selected = rim & (np.floor(ANGLE * 4 / np.pi) == sector)
            ys, xs = np.where(selected)
            if ys.size < 100:
                continue
            inner = tuple(slice(a.min(), a.max() + 1) for a in (ys, xs))
            search = tuple(slice(s.start - MAX_SHIFT, s.stop + MAX_SHIFT) for s in inner)
            self.rim.append(RimRegion(sector // 2, selected[inner], inner, search))

    def project(self, points, age):
        """Project old native y,x to directions at the new time and invert locally."""
        coords = points.T
        directions = np.stack([ndimage.map_coordinates(field, coords, order=1, prefilter=False)
                               for field in self.directions.transpose(2, 0, 1)], axis=-1)
        theta = -2 * np.pi * age / SIDEREAL_DAY
        spin = directions * np.cos(theta) + np.cross(self.pole, directions) * np.sin(theta)
        spin += (directions @ self.pole)[:, None] * self.pole * (1 - np.cos(theta))
        good = np.isfinite(spin).all(axis=1)
        result = np.full_like(points, np.nan, dtype=float)
        if not good.any():
            return result
        _, nearest = self.tree.query(spin[good])
        y, x = self.rows[nearest], self.columns[nearest]
        center = self.directions[y, x]
        dy = (self.directions[y + 1, x] - self.directions[y - 1, x]) / 2
        dx = (self.directions[y, x + 1] - self.directions[y, x - 1]) / 2
        basis = np.stack((dy, dx), axis=-1)
        local = np.einsum("nij,nj->ni", np.linalg.pinv(basis), spin[good] - center)
        # Query must land within the nearest center's cell. No extrapolation of
        # clipped sky across the aperture boundary or a missing skymap column.
        success = np.max(np.abs(local), axis=1) <= .85
        result[np.flatnonzero(good)[success]] = np.column_stack((y, x))[success] + local[success]
        return result


@dataclass
class Points:
    yx: np.ndarray
    flux: np.ndarray


def optical_points(image, mask):
    """Extract sparse, compact multi-pixel peaks on the native luma raster."""
    smooth = ndimage.gaussian_filter(image, .8)
    high = smooth - ndimage.gaussian_filter(image, 2.5)
    samples = high[mask]
    mad = np.median(np.abs(samples - np.median(samples))) * 1.4826
    peaks = mask & (high >= max(.6, 5 * mad)) & (high == ndimage.maximum_filter(high, size=7))
    y, x = np.where(peaks)
    if not y.size:
        return Points(np.empty((0, 2)), np.empty(0))
    local = image[y[:, None] + OFFSETS[:, 0], x[:, None] + OFFSETS[:, 1]]
    baseline = np.median(local[:, np.sum(OFFSETS**2, axis=1) >= 4], axis=1)
    weights = np.maximum(local - baseline[:, None], 0)
    flux = weights.sum(axis=1)
    keep = (flux > 0) & (image[y, x] < 252)
    weights = weights[keep] / flux[keep, None]
    offset = weights @ OFFSETS
    centered = OFFSETS - offset[:, None, :]
    covariance = np.einsum("ni,nij,nik->njk", weights, centered, centered)
    eig = np.linalg.eigvalsh(covariance)
    compact = (eig[:, 0] >= .18) & (eig[:, 1] <= 3.5) & (eig[:, 1] <= 4 * eig[:, 0])
    return Points((np.column_stack((y[keep], x[keep])) + offset)[compact], flux[keep][compact])


@dataclass
class Exposure:
    rim: np.ndarray
    stars: Points


def prepare(luma, geometry):
    if luma.shape != (SIDE, SIDE) or not np.isfinite(luma).all():
        raise ValueError("Expected finite native luma")
    image = np.asarray(luma, dtype=np.float32)
    rim = ndimage.gaussian_filter(image, 1.) - ndimage.gaussian_filter(image, 4.)
    return Exposure(rim, optical_points(image, geometry.core))


def rim_shift(current, previous, geometry):
    votes = [vote for region in geometry.rim if (vote := region.vote(current, previous)) is not None]
    if len(votes) < 4:
        return dict(shift_yx=None, votes=votes)
    shifts = np.asarray([vote[1] for vote in votes])
    vote_quadrants = np.asarray([vote[0] for vote in votes])
    best = []
    for shift in np.unique(shifts, axis=0):
        agree = np.flatnonzero(np.max(np.abs(shifts - shift), axis=1) <= 1)
        if len(agree) > len(best) and np.unique(vote_quadrants[agree]).size >= 3:
            best = agree
    estimate = np.median(shifts[best], axis=0) if len(best) >= 4 and 2 * len(best) > len(votes) else None
    return dict(shift_yx=estimate.tolist() if estimate is not None else None, votes=votes)


def point_neighbors(current, previous, expected, radius):
    usable = np.flatnonzero(np.isfinite(expected).all(axis=1))
    if not usable.size or not current.yx.size:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    candidates = cKDTree(expected[usable]).sparse_distance_matrix(cKDTree(current.yx), radius,
                                                                   output_type="coo_matrix")
    old, new = usable[candidates.row], candidates.col
    ratio = current.flux[new] / previous.flux[old]
    flux_match = (ratio >= .35) & (ratio <= 3.)
    return old[flux_match], new[flux_match]


def unique_matches(old, new, delta, shift):
    """Only mutually nearest candidate points may vote for the shift."""
    radius = np.linalg.norm(delta - shift, axis=1)
    neighbors = np.flatnonzero(radius <= MAX_POINT_ERROR)
    nearest = neighbors[np.argsort(radius[neighbors], kind="stable")]
    nearest_old = nearest[np.unique(old[nearest], return_index=True)[1]]
    nearest_new = nearest[np.unique(new[nearest], return_index=True)[1]]
    return np.intersect1d(nearest_old, nearest_new)


def star_shift(current, previous, geometry, age):
    expected = geometry.project(previous.yx, age)
    old, new = point_neighbors(current, previous, expected, MAX_SHIFT * np.sqrt(2) + MAX_POINT_ERROR)
    delta = current.yx[new] - expected[old]
    outcome = dict(shift_yx=None, reason="low_support", current_points=len(current.yx),
                   previous_points=len(previous.yx), candidate_pairs=len(old), matches=0,
                   quadrants=0, stationary_matches=None, median_sidereal_native_px=None)
    if len(old) < MIN_STARS:
        return outcome
    minimum = max(MIN_STARS, int(np.ceil(.1 * min(len(current.yx), len(previous.yx)))))
    solutions = []
    for trial in GRID:
        close = np.flatnonzero(np.max(np.abs(delta - trial), axis=1) <= 1.25)
        if close.size < minimum:
            continue
        shift = np.median(delta[close], axis=0)
        chosen = unique_matches(old, new, delta, shift)
        if chosen.size < minimum:
            continue
        shift = np.median(delta[chosen], axis=0)
        chosen = unique_matches(old, new, delta, shift)
        if chosen.size < minimum or np.max(np.abs(shift)) >= MAX_SHIFT:
            continue
        locations = current.yx[new[chosen]]
        quadrants = np.unique((locations[:, 0] > CENTER) * 2 + (locations[:, 1] > CENTER)).size
        if quadrants >= 3:
            error = np.median(np.linalg.norm(delta[chosen] - shift, axis=1))
            solutions.append((len(chosen), error, shift, chosen, quadrants))
    if not solutions:
        return outcome
    solutions.sort(key=lambda item: (-item[0], item[1]))
    count, _, shift, chosen, quadrants = solutions[0]
    outcome.update(matches=count, quadrants=quadrants)
    if any(size >= .65 * count and np.linalg.norm(other - shift) > 1.75
           for size, _, other, _, _ in solutions[1:]):
        return dict(outcome, reason="ambiguous_translation")
    if age >= 300:
        fixed_old, fixed_new = point_neighbors(current, previous, previous.yx,
                                                np.linalg.norm(shift) + MAX_POINT_ERROR)
        fixed_delta = current.yx[fixed_new] - previous.yx[fixed_old]
        stationary = len(unique_matches(fixed_old, fixed_new, fixed_delta, shift))
        displacement = float(np.median(np.linalg.norm(expected[old[chosen]] - previous.yx[old[chosen]],
                                                      axis=1)))
        outcome.update(stationary_matches=stationary, median_sidereal_native_px=displacement)
        if displacement < 2 or stationary >= .6 * count:
            return dict(outcome, reason="stationary_competitor")
    return dict(outcome, shift_yx=shift.tolist(), reason="supported")


def compare(current, previous, geometry, age):
    if not np.isfinite(age) or age < 0:
        raise ValueError("Expected a finite nonnegative gap in UTC seconds")
    rim = rim_shift(current.rim, previous.rim, geometry)
    stars = star_shift(current.stars, previous.stars, geometry, age)
    a, b = rim["shift_yx"], stars["shift_yx"]
    if b is None:
        decision = "unverified_core"
    elif a is None:
        decision = "unverified_rim"
    elif np.linalg.norm(np.subtract(a, b)) > 1.25:
        decision = "inconsistent_shifts"
    elif max(np.linalg.norm(a), np.linalg.norm(b)) > MAX_ZERO_SHIFT:
        decision = "global_shift"
    else:
        decision = "aligned"
    return dict(decision=decision, rim=rim, stars=stars)
