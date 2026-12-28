"""Cross-fitted empirical pupil templates for offline companion discovery."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot

import numpy as np
from scipy import ndimage, optimize, signal

from . import companion_photometry as photo
from . import companions

GRID_STEP = 1 / 24
GRID_HALF = 32
GRID = np.arange(-GRID_HALF, GRID_HALF + 1) * GRID_STEP
GY, GX = np.meshgrid(GRID, GRID, indexing="ij")
DISTANCE = np.hypot(GX, GY)


@dataclass(frozen=True)
class Template:
    image: np.ndarray
    hfr_scale: float
    donor_centers: tuple[tuple[float, float], ...]

    def evaluate(self, x, y, center, radius):
        cx, cy = center
        coords = [(y - cy) / (radius * GRID_STEP) + GRID_HALF, (x - cx) / (radius * GRID_STEP) + GRID_HALF]
        return ndimage.map_coordinates(self.image, coords, order=1, mode="constant", prefilter=False) / radius**2


@dataclass(frozen=True)
class Donor:
    x: float
    y: float
    radius: float
    image: np.ndarray


@dataclass(frozen=True)
class Candidate:
    x: float
    y: float
    radius: float
    flux_adu: float
    hfr_px: float
    z: float
    halves: tuple[float, float]


@dataclass(frozen=True)
class Station:
    exposure: companions.Exposure
    anchors: list[dict]
    donors: tuple[Donor, ...]
    noise: float


@dataclass(frozen=True)
class LocalImage:
    signal: np.ndarray
    xx: np.ndarray
    yy: np.ndarray
    center: tuple[float, float]
    radius: float
    primary_flux: float
    clear: np.ndarray
    noise: float


def _position(row):
    return row["x"], row["y"]


def _patch(exposure, x, y, half):
    x0, x1 = int(np.floor(x - half)), int(np.ceil(x + half)) + 1
    y0, y1 = int(np.floor(y - half)), int(np.ceil(y + half)) + 1
    if min(x0, y0) < 0 or x1 > exposure.image.shape[1] or y1 > exposure.image.shape[0]:
        return None
    yy, xx = np.mgrid[y0:y1, x0:x1]
    region = np.s_[y0:y1, x0:x1]
    return exposure.image[region].astype(float), exposure.bad[region], xx, yy


def _plane(obs, xx, yy, mask):
    coords = [np.ones_like(obs), xx, yy]
    design = np.column_stack([a[mask] for a in coords])
    coeff = np.linalg.lstsq(design, obs[mask], rcond=None)[0]
    return coeff[0] + coeff[1] * xx + coeff[2] * yy


def _donor_stamp(exposure, row, noise):
    x, y, radius = row["x"], row["y"], row["r"]
    patch = _patch(exposure, x, y, 1.46 * radius)
    if patch is None:
        return None
    data, bad, xx, yy = patch
    xx, yy = (xx - x) / radius, (yy - y) / radius
    d = np.hypot(xx, yy)
    if bad[d < 1.43].any():
        return None
    outside = (d > 1.19) & (d < 1.43)
    sky = _plane(data, xx, yy, outside)
    residual = data - sky
    if np.median(abs(residual[outside])) > 1.0 * noise:
        return None
    xs = x + GX * radius
    ys = y + GY * radius
    values = ndimage.map_coordinates(
        residual, [ys - (y + yy[0, 0] * radius), xs - (x + xx[0, 0] * radius)],
        order=1, mode="constant", prefilter=False,
    )
    values[DISTANCE >= 1.24] = 0
    total = values.sum() * GRID_STEP**2
    if total <= 0:
        return None
    return Donor(x, y, radius, values / total)


def measure(exposure):
    """Find bright peers independently supported by both shape detectors."""
    anchors = exposure.supplemented()
    noise = photo.image_noise(exposure.image, exposure.bad)
    if not np.isfinite(noise) or noise <= 0:
        return Station(exposure, anchors, (), noise)
    donors = []
    for i, j in companions._matches(exposure.radial, exposure.joint, 1.5).items():
        raw, peer = exposure.radial[i], exposure.joint[j]
        x, y, scale = peer["x"], peer["y"], peer["r"]
        if peer.get("group") != 1 or min(raw["snr"], peer["snr"]) < 7 or abs(scale / raw["r"] - 1) > 0.10:
            continue
        if any(
            2.0 < hypot(a["x"] - x, a["y"] - y) < 1.43 * (a["r"] + scale)
            for a in anchors
        ):
            continue
        stamp = _donor_stamp(exposure, peer, noise)
        if stamp is not None:
            donors.append(stamp)
    return Station(exposure, anchors, tuple(donors), noise)


def _template(donors, averaged):
    core = np.median(np.stack([d.image for d in donors]), axis=0)
    core = ndimage.gaussian_filter(core, 0.54)
    radial = DISTANCE < 1.26
    if averaged:
        index = np.rint(DISTANCE / GRID_STEP).astype(int)
        sums = np.bincount(index[radial], core[radial])
        counts = np.bincount(index[radial])
        core[radial] = sums[index[radial]] / counts[index[radial]]
    core = np.where(radial, np.maximum(core, 0), 0)
    core /= core.sum() * GRID_STEP**2
    order = np.argsort(DISTANCE.ravel())
    cumulative = np.cumsum(core.ravel()[order])
    hfr = DISTANCE.ravel()[order[np.searchsorted(cumulative, cumulative[-1] / 2)]]
    return Template(core, float(hfr), tuple((d.x, d.y) for d in donors))


def templates(station, anchor, averaged=False):
    """Make disjoint templates from peers away from the target footprint."""
    x, y, radius = anchor["x"], anchor["y"], anchor["r"]
    clean = sorted(
        (
            d for d in station.donors
            # Include both the entire possible companion footprint and the
            # donor stamp, with room for center and radius refinement.
            if hypot(d.x - x, d.y - y) > 3.10 * radius + 1.46 * d.radius + 11.0
            and abs(d.radius / radius - 1.0) < 0.18
        ),
        key=lambda d: (d.y, d.x),
    )
    if len(clean) < 6:
        return None
    return _template(clean[::2], averaged), _template(clean[1::2], averaged)


def _fit_primary(station, anchor, template):
    x0, y0, r0 = anchor["x"], anchor["y"], anchor["r"]
    available = _patch(station.exposure, x0, y0, 3.12 * r0)
    if available is None:
        # The trial patch can clip an image edge if the local ring remains
        # in-frame. Use the image boundary as a hard limit for discovery.
        h, w = station.exposure.image.shape
        x1, x2 = max(0, int(x0 - 3.12 * r0)), min(w, int(x0 + 3.12 * r0) + 1)
        y1, y2 = max(0, int(y0 - 3.12 * r0)), min(h, int(y0 + 3.12 * r0) + 1)
        yy, xx = np.mgrid[y1:y2, x1:x2]
        available = station.exposure.image[y1:y2, x1:x2], station.exposure.bad[y1:y2, x1:x2], xx, yy
    data, bad, xx, yy = available
    dist = np.hypot(xx - x0, yy - y0)
    if bad[dist < 1.24 * r0].any():
        return None
    near = (dist < 1.20 * r0) & ~bad & ((xx + 2 * yy) % 3 == 0)
    usable = ~bad
    for other in station.anchors:
        if hypot(other["x"] - x0, other["y"] - y0) > 2.5:
            usable &= np.hypot(xx - other["x"], yy - other["y"]) > 1.25 * other["r"]
    outside = (dist > 2.77 * r0) & usable
    if outside.sum() < 60 or near.sum() < 100:
        return None
    sky = _plane(data, (xx - x0) / r0, (yy - y0) / r0, outside)
    obs = data - sky
    step = max(1.0, min(2.0, 0.06 * r0))
    initial_flux = max(1.0, obs[dist < r0].sum())
    selected_x, selected_y, selected = xx[near], yy[near], obs[near]

    def residual(params):
        x, y, radius, factor = params
        return (
            factor * initial_flux * template.evaluate(selected_x, selected_y, (x, y), radius) - selected
        ) / station.noise

    result = optimize.least_squares(
        residual, [x0, y0, r0, 1.0],
        bounds=([x0 - step, y0 - step, r0 - step, 0.5], [x0 + step, y0 + step, r0 + step, 1.6]),
        loss="soft_l1", f_scale=2.5, max_nfev=20,
    )
    x, y, radius, factor = result.x
    if abs(result.x[3] - 1) >= 0.59:
        return None
    model = factor * initial_flux * template.evaluate(xx, yy, (x, y), radius)
    clear = (np.hypot(xx - x, yy - y) > 1.19 * radius) & usable
    return LocalImage(obs - model, xx, yy, (float(x), float(y)), float(radius),
                      float(factor * initial_flux), clear, station.noise)


def _kernel(template, radius):
    h = int(np.ceil(1.26 * radius))
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
    return template.evaluate(xx, yy, (0, 0), radius)


def _search(local, template):
    kernel = _kernel(template, local.radius)[::-1, ::-1]
    inner = signal.fftconvolve(np.where(local.clear, local.signal, 0.0), kernel, mode="same")
    norm = signal.fftconvolve(local.clear.astype(float), kernel**2, mode="same")
    dist = np.hypot(local.xx - local.center[0], local.yy - local.center[1])
    valid = (
        (dist > 0.36 * local.radius) & (dist < 1.85 * local.radius)
        & (norm > 0.09 * np.sum(kernel**2))
    )
    if not valid.any():
        return None
    z = np.where(valid, inner / np.sqrt(np.maximum(norm, 1e-14)) / local.noise, -np.inf)
    i, j = np.unravel_index(np.argmax(z), z.shape)
    return float(local.xx[i, j]), float(local.yy[i, j]), float(z[i, j])


def _evaluate(local, template, center):
    use = local.clear & (np.hypot(local.xx - center[0], local.yy - center[1]) < 1.37 * local.radius + 2.5)
    xx, yy = local.xx[use], local.yy[use]
    values = local.signal[use]
    direction = np.asarray(center) - local.center
    radius = local.radius
    start = template.evaluate(xx, yy, center, radius)
    power = start @ start
    initial_flux = start @ values / power if power > 0 else 0.0
    if initial_flux <= 0:
        return None

    def residual(params):
        x, y, r, scale = params
        return (
            scale * initial_flux * template.evaluate(xx, yy, (x, y), r) - values
        ) / local.noise

    delta = 2.3
    x0, y0 = center
    result = optimize.least_squares(
        residual, [x0, y0, radius, 1.0],
        bounds=([x0 - delta, y0 - delta, radius - 1.6, 0.45],
                [x0 + delta, y0 + delta, radius + 1.6, 1.9]),
        loss="soft_l1", f_scale=2.5, max_nfev=14,
    )
    x, y, radius, scale = result.x
    kernel = template.evaluate(xx, yy, (x, y), radius)
    norm = np.linalg.norm(kernel)
    if norm <= 0:
        return None
    selected = (xx - x) * direction[1] - (yy - y) * direction[0] > 0
    halves = []
    for subset in (selected, ~selected):
        power = np.linalg.norm(kernel[subset])
        halves.append(float(kernel[subset] @ values[subset] / (power * local.noise)) if power > 0 else 0.0)
    return Candidate(float(x), float(y), float(radius), float(scale * initial_flux),
                     float(radius * template.hfr_scale), float(kernel @ values / (norm * local.noise)), tuple(halves))


def assess_pair(left, right, anchors, averaged=False):
    """Find a station-consistent companion using disjoint donor folds."""
    fits = [templates(s, a, averaged) for s, a in zip((left, right), anchors, strict=True)]
    if any(fold is None for fold in fits):
        return None, "insufficient_isolated_peers"
    first = [
        _fit_primary(station, anchor, fold[0])
        for station, anchor, fold in zip((left, right), anchors, fits, strict=True)
    ]
    if any(item is None for item in first):
        return None, "primary_support"
    suggested = [_search(local, fold[0]) for local, fold in zip(first, fits, strict=True)]
    if any(hit is None or hit[2] < 6.0 for hit in suggested):
        return None, "search_support"
    differences = [(x - local.center[0], y - local.center[1]) for (x, y, _), local in zip(suggested, first, strict=True)]
    if hypot(differences[0][0] - differences[1][0], differences[0][1] - differences[1][1]) > 2.5:
        return None, "position_disagreement"
    offset = np.mean(differences, axis=0)
    verified = [
        _fit_primary(station, anchor, fold[1])
        for station, anchor, fold in zip((left, right), anchors, fits, strict=True)
    ]
    if any(item is None for item in verified):
        return None, "validation_primary"
    candidates = [
        _evaluate(local, fold[1], np.asarray(local.center) + offset)
        for local, fold in zip(verified, fits, strict=True)
    ]
    if any(p is None or p.z < 7.0 or min(p.halves) < 3.0 for p in candidates):
        return None, "validation_support"
    shifts = [np.asarray((p.x, p.y)) - l.center for p, l in zip(candidates, verified, strict=True)]
    if np.linalg.norm(shifts[0] - shifts[1]) > 1.9:
        return None, "validation_position"
    scales = [p.radius / l.radius for p, l in zip(candidates, verified, strict=True)]
    if abs(scales[0] - scales[1]) > 0.075:
        return None, "validation_radius"
    a, b = [p.flux_adu / l.primary_flux for p, l in zip(candidates, verified, strict=True)]
    if min(a, b) < 0.025 or max(a, b) > 0.75 or max(a, b) > 1.45 * min(a, b):
        return None, "flux_disagreement"
    return tuple(candidates), "accepted"


def discover(left, right, science_shape, averaged=False):
    """Search uniquely registered bright anchors in the science footprint."""
    stations = left, right
    h, w = science_shape
    anchors = [
        [
            row for row in station.exposure.radial
            if 0 <= row["x"] < w and 0 <= row["y"] < h and row.get("snr", 0.0) >= 6
        ]
        for station in stations
    ]
    detections = []
    status = {}
    for i, j in companions._matches(*anchors, 3.0).items():
        pair = anchors[0][i], anchors[1][j]
        crowded = any(
            2.5 < hypot(q["x"] - a["x"], q["y"] - a["y"]) < 1.92 * a["r"]
            for station, a in zip(stations, pair, strict=True)
            for q in station.anchors
        )
        if crowded:
            reason = "existing_neighbor"
        else:
            found, reason = assess_pair(left, right, pair, averaged=averaged)
            if found is not None:
                inside = all(0 <= p.x < w and 0 <= p.y < h for p in found)
                distinct = all(
                    hypot(p.x - existing[s].x, p.y - existing[s].y) > 2.0
                    for s, p in enumerate(found)
                    for existing in detections
                )
                if inside and distinct:
                    detections.append(found)
                else:
                    reason = "duplicate_or_outside"
        status[reason] = status.get(reason, 0) + 1
    return detections, status
