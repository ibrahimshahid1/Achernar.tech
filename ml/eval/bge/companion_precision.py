"""Independent signed aperture HFR with explicit geometry controls."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import aperture_shapes
from . import companion_width as width
from .scenarios import circle_pixel_overlap


@dataclass(frozen=True)
class Patch:
    x: np.ndarray
    y: np.ndarray
    raw: np.ndarray
    bad: np.ndarray
    sky: np.ndarray
    center: tuple[float, float]
    aperture: float


def prepare(exposure, anchor, original):
    """Recover the original affine sky and include all boundary pixels."""
    if original is None:
        return None
    x, y = anchor["x"], anchor["y"]
    radius = 1.18 * anchor["r"]
    h, w = exposure.image.shape
    reach = radius + 4.0
    x0, x1 = max(0, int(x - reach)), min(w, int(x + reach) + 2)
    y0, y1 = max(0, int(y - reach)), min(h, int(y + reach) + 2)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    sky = exposure.image[original.y, original.x] - original.values
    design = np.column_stack((np.ones(len(sky)), original.x - x, original.y - y))
    coeff = np.linalg.lstsq(design, sky, rcond=None)[0]
    level = coeff[0] + coeff[1] * (xx - x) + coeff[2] * (yy - y)
    return Patch(xx, yy, exposure.image[y0:y1, x0:x1], exposure.bad[y0:y1, x0:x1], level, (x, y), radius)


def _covered(patch, center):
    x, y = center
    if min(x - patch.x.min(), patch.x.max() - x, y - patch.y.min(), patch.y.max() - y) < patch.aperture - 0.5:
        return False
    near = np.hypot(
        np.maximum(abs(patch.x - x) - 0.5, 0),
        np.maximum(abs(patch.y - y) - 0.5, 0),
    )
    return not patch.bad[near < patch.aperture].any()


def evaluate(patch, values, center, fractional):
    if not _covered(patch, center):
        return None
    if fractional:
        # Off-aperture invalid pixels contribute zero to the signed cumulative sum.
        image = np.where(patch.bad, 0.0, values)
        local = center[0] - patch.x[0, 0], center[1] - patch.y[0, 0]
        result = aperture_shapes._SignedDisk(image, *local).half(patch.aperture)
        return None if result is None else width.Photometry(result[1], result[0])
    distance = np.hypot(patch.x - center[0], patch.y - center[1])
    inside = distance <= patch.aperture
    order = np.argsort(distance[inside], kind="stable")
    aperture = width.Aperture(patch.x[inside][order], patch.y[inside][order], distance[inside][order], values[inside][order])
    return aperture.measure(aperture.values)


def centroid(patch, values):
    """Refine a center using the signed flux of the available image."""
    initial = np.asarray(patch.center)
    current = initial
    for _ in range(2):
        if not _covered(patch, current):
            return None
        x, y = patch.x - current[0], patch.y - current[1]
        take = (np.hypot(x, y) < patch.aperture + 0.72) & ~patch.bad
        weights = np.clip(circle_pixel_overlap(
            x[take] - 0.5, x[take] + 0.5, y[take] - 0.5, y[take] + 0.5, patch.aperture
        ), 0, 1) * values[take]
        total = weights.sum()
        if total <= 0:
            return None
        current = current + np.array([x[take] @ weights, y[take] @ weights]) / total
        if np.linalg.norm(current - initial) > min(2.3, 0.09 * patch.aperture):
            return None
    return tuple(current)


def removed_light(patch, measurement):
    if measurement is None:
        return np.zeros_like(patch.raw)
    q = measurement.candidate
    return q.flux_adu * measurement.template.evaluate(patch.x, patch.y, (q.x, q.y), q.radius)


def measurements(patch, source):
    """Factor geometry, integration and subtraction without changing the mask or sky."""
    if patch is None:
        return {}, {}
    data = patch.raw - patch.sky
    results = {}
    centers = {}
    images = [("raw", data)]
    if source is not None:
        images.append(("subtracted", data - removed_light(patch, source)))
    for name, values in images:
        centers[name] = centroid(patch, values)
        for center_name, center in (("anchor", patch.center), ("centroid", centers[name])):
            for kernel, fractional in (("point", False), ("fractional", True)):
                result = None if center is None else evaluate(patch, values, center, fractional)
                results[f"{name}/{center_name}/{kernel}"] = result
    if source is None:
        centers["subtracted"] = centers["raw"]
        results.update({k.replace("raw/", "subtracted/"): v for k, v in list(results.items())})
    return results, centers


def separate(raw, photometry, width_readings):
    """Use fractional raw-image widths and retain the selected aperture flux."""
    if None in width_readings:
        return tuple(
            None if baseline is None or flux is None else width.Photometry(flux.flux, baseline.hfr)
            for baseline, flux in zip(raw, photometry, strict=True)
        ), "original_width"
    return tuple(width.Photometry(flux.flux, hfr.hfr) for flux, hfr in zip(photometry, width_readings, strict=True)), "fractional_raw_width"


def recentered(raw, photometry, measured):
    """Use independent centroid and fractional width with the prior paired guard."""
    fallback = tuple(
        None if baseline is None or flux is None else width.Photometry(flux.flux, baseline.hfr)
        for baseline, flux in zip(raw, photometry, strict=True)
    )
    if None in measured:
        return fallback, "centroid_support"
    if any(abs(a.hfr - b.hfr) > 0.65 for a, b in zip(raw, measured, strict=True)):
        return fallback, "endpoint_change"
    if abs((measured[1].hfr - measured[0].hfr) - (raw[1].hfr - raw[0].hfr)) > 0.50:
        return fallback, "trend_change"
    return tuple(width.Photometry(flux.flux, hfr.hfr) for flux, hfr in zip(photometry, measured, strict=True)), "fractional_recentered_width"
