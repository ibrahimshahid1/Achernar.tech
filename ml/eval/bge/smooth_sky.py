"""Offline illumination models for smooth fields and compact peaks on emission.

All fits use detector observations only. Keep the experimental SEP estimate,
its invalid masks and its RMS as the fallback. No runtime selection, online
autofocus, or change to the original acceptance comparator.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from numpy.polynomial.chebyshev import chebvander
from scipy.ndimage import binary_dilation, gaussian_filter

from . import python_methods as pm


METHOD = "python_sep__n28g4"
TILE = 4
DEGREE = 4
MAX_FIT_TILES = 65536
SAMPLE_SEED = 1726439201


def _fit(basis, values, scatter):
    """Bound the robust solve. Check residuals and spatial support on every tile."""
    if len(values) <= MAX_FIT_TILES:
        return _solve_tiles(basis, values, scatter)
    rng = np.random.Generator(np.random.PCG64(SAMPLE_SEED))
    selected = np.sort(rng.choice(len(values), size=MAX_FIT_TILES, replace=False))
    reduced = np.asfortranarray(basis[selected])
    fitted = _solve_tiles(reduced, values[selected], scatter)
    if fitted is None:
        return None
    coeff = fitted[0]
    error = (values - basis @ coeff) / scatter
    return coeff, error, _tukey(error)


def _tukey(error):
    return np.maximum(1. - (error/4.685)**2, 0.)**2


def _solve_tiles(basis, values, scatter):
    # Start below positive source wings, then fit the symmetric sky mode
    # without giving distant positive or negative residuals any weight.
    weights = np.ones(len(values))
    for step in range(30):
        normal = (basis.T * weights) @ basis
        if np.linalg.cond(normal) > 1e7:
            return None
        coeff = np.linalg.solve(normal, basis.T @ (values * weights))
        error = (values - basis @ coeff) / scatter
        if step < 17:
            weights = np.where(error > 0, .2, .8) / np.hypot(error, .3)
        else:
            weights = _tukey(error)
    return coeff, error, weights


def illumination(image, excluded, *, planar=False):
    """Fourth-order 2-D illumination, conditional on distributed sky support.

    Return (level or None, diagnostics). A structured residual or weak spatial
    support makes this global model inappropriate. Coordinates are pixel centers.
    """
    image, excluded = np.asarray(image), np.asarray(excluded)
    if image.ndim != 2 or excluded.shape != image.shape or excluded.dtype != np.bool_:
        raise ValueError("Expected a detector image and matching Boolean mask")
    h, w = image.shape
    if min(h, w) < 96:
        return None, {"reason": "small_frame"}
    hh, ww = h//TILE, w//TILE
    valid = ~excluded & np.isfinite(image)
    blocks = (image[:hh*TILE, :ww*TILE].reshape(hh, TILE, ww, TILE).transpose(0, 2, 1, 3))
    keep = valid[:hh*TILE, :ww*TILE].reshape(hh, TILE, ww, TILE).all((1, 3))
    iy, ix = np.nonzero(keep)
    if len(iy) < .6 * keep.size:
        return None, {"reason": "tile_support"}
    tiles = blocks[keep].astype(float)
    # Adjacent 2x2 diagonal differences reject constant and linear sky.
    high = (tiles[:, ::2, ::2] - tiles[:, 1::2, ::2] -
            tiles[:, ::2, 1::2] + tiles[:, 1::2, 1::2]) / 2.
    sigma = float(np.median(np.abs(high)) / .67449)
    if not np.isfinite(sigma) or sigma <= 0:
        return None, {"reason": "no_scatter"}
    x = (ix+.5) * (2*TILE/w) - 1.
    y = (iy+.5) * (2*TILE/h) - 1.
    i, j = np.triu_indices(DEGREE+1)
    j = j-i
    basis = chebvander(x, DEGREE)[:, i] * chebvander(y, DEGREE)[:, j]
    medians = np.median(tiles, axis=(1, 2))
    scatter = 1.2533*sigma/TILE
    result = _fit(basis, medians, scatter)
    if result is None:
        return None, {"reason": "ill_conditioned"}
    coeff, error, weights = result
    good = weights > .5
    regions = (iy * 4 // hh)*4 + ix * 4 // ww
    coverage = np.bincount(regions[good], minlength=16) / (keep.size/16)
    curved = coeff.copy()
    curved[i+j < 2] = 0.
    report = dict(noise=sigma, tile_support=float(good.sum()/keep.size),
                  min_region=float(coverage.min()), negative_tail=float((error < -3).mean()),
                  curvature=float(np.std(basis @ curved)/sigma))
    if report["tile_support"] < .35 or report["min_region"] < .25:
        return None, dict(report, reason="unconstrained_region")
    if report["negative_tail"] > .005:
        return None, dict(report, reason="structured_residual")
    use_plane = planar and report["curvature"] <= .1
    if report["curvature"] < 1. and not use_plane:
        return None, dict(report, reason="low_curvature")
    # A robust residual cut still admits faint wings surrounding bright peaks.
    # Refit away from them when every quadrant of every half-frame retains
    # coverage. A broad defocused field may only support the first fit.
    bright = np.zeros_like(keep)
    bright[keep] = error > 5.
    independent = ~binary_dilation(bright, iterations=4)[keep]
    report.update(wing_support=float(independent.sum()/keep.size), wing_refit=False)
    if bright.any() and report["wing_support"] >= .4:
        refined = _fit(basis[independent], medians[independent], scatter)
        if refined is not None:
            new_coeff, new_error, new_weights = refined
            blocks = np.bincount(regions[independent][new_weights > .5], minlength=16)
            if (blocks.min() >= .25 * keep.size/16 and (new_error < -3).mean() <= .005
                    and (new_weights > .5).sum() >= .35 * keep.size):
                coeff = new_coeff
                report["wing_refit"] = True
    if use_plane:
        # A near-flat field does not warrant a flexible surface. Require
        # distributed support a second time after dropping all curvature.
        linear = i+j <= 1
        use = independent if report["wing_refit"] else np.ones_like(independent)
        reduced = _fit(basis[use][:, linear], medians[use], scatter)
        if reduced is None or (reduced[1] < -3).mean() > .005:
            return None, dict(report, reason="nonplanar")
        blocks = np.bincount(regions[use][reduced[2] > .5], minlength=16)
        if blocks.min() < .25 * keep.size/16 or (reduced[2] > .5).sum() < .35 * keep.size:
            return None, dict(report, reason="unconstrained_plane")
        coeff = np.zeros_like(coeff)
        coeff[linear] = reduced[0]
        report["plane"] = True
    matrix = np.zeros((DEGREE+1, DEGREE+1))
    matrix[i, j] = coeff
    vx = chebvander((np.arange(w)+.5)*(2/w)-1., DEGREE)
    vy = chebvander((np.arange(h)+.5)*(2/h)-1., DEGREE)
    level = np.ascontiguousarray(vy @ matrix.T @ vx.T, dtype=np.float32)
    if not np.isfinite(level).all():
        return None, dict(report, reason="invalid_fit")
    return level, dict(report, reason="applied")


def unresolved_knots(image, excluded, base, catalog, mesh):
    """Locate compact peaks offset from the centroids of large SEP components.

    Require a round peak in an independent extraction as well as contrast
    above the surrounding border, including for deblended children.
    """
    # Look for a large footprint while excluding narrow ridges.
    large = [obj for obj in catalog if obj["npix"] >= 1024 and obj["a"]*obj["b"] >= 100
             and obj["b"] >= .35*obj["a"]
             and not obj["truncated"]]
    if not large:
        return []
    first = pm.python_sep_variant_background(image, {"bad_pixel": excluded}, "frame_wide_v1",
                                             {"bw": mesh, "bh": mesh}, method="python_sep__n1g1")
    if first.noise_status != "measured":
        return []
    check = pm.detect_and_gate(image, {"bad_pixel": excluded}, first,
                               pm.variant_star_gates("python_sep__n1g1"))
    points = [c for c in check.get("candidates") or [] if c["a"] <= 4 and c["b"] >= .8*c["a"]
              and not c["truncated"]]
    matches = []
    for obj in large:
        for star in points:
            x, y = round(star["x"]), round(star["y"])
            if (not obj["xmin"] <= x <= obj["xmax"] or not obj["ymin"] <= y <= obj["ymax"]
                    or np.hypot(x-obj["x"], y-obj["y"]) < 2*star["a"]
                    or min(x, y, image.shape[1]-x-1, image.shape[0]-y-1) < 6):
                continue
            stamp = np.s_[y-6:y+7, x-6:x+7]
            if excluded[stamp].any():
                continue
            peak = np.max(image[y-1:y+2, x-1:x+2])
            border = np.r_[image[y-5, x-4:x+5], image[y+5, x-4:x+5],
                           image[y-4:y+5, x-5], image[y-4:y+5, x+5]]
            if (peak-np.median(image[stamp]) > 8*base.rms[y, x]
                    and peak-np.max(border) > 4*base.rms[y, x]
                    and not any(np.hypot(c["x"]-x, c["y"]-y) < 4 for c in catalog)):
                matches.append((obj["x"], obj["y"], obj["a"]))
                break
    return matches


def adjust(image, excluded, estimate, catalog, *, mesh=64):
    """Preserve invalidity and local RMS. Only the sky level is experimental."""
    if (estimate.noise_status != "measured" or estimate.level_status != "measured"
            or estimate.spatial_background is None or not estimate.spatial):
        return estimate, {"reason": "unsupported", "knots": 0}
    if (excluded.shape != image.shape or excluded.dtype != np.bool_
            or np.shape(estimate.back) != image.shape or np.shape(estimate.rms) != image.shape):
        raise ValueError("Incompatible spatial background")
    # SEP already removed a locally supported diffuse structure. A global
    # polynomial would erase that correction and expose the ridge as stars.
    if (estimate.refinement or {}).get("continuum_pixels", 0) > 0:
        return estimate, {"reason": "preserved_continuum", "knots": 0}
    invalid = estimate.spatial_background.invalid_mask
    bad = excluded | ~np.isfinite(image)
    if invalid is not None:
        bad |= invalid
    level, report = illumination(image, bad, planar=True)
    if level is not None and report.get("plane"):
        # Detector noise gives a scale for the uncertainty of a mesh median.
        # This is a conservative design heuristic, not a statistical test.
        delta = (level[~bad] - estimate.back[~bad]).astype(float)
        report["discrepancy"] = float(np.sqrt(np.mean(delta**2)))
        if report["discrepancy"] <= 3 * 1.2533 * report["noise"] / mesh:
            level = None
            report["reason"] = "consistent_plane"
    matches = unresolved_knots(image, bad, estimate, catalog, mesh)
    if matches:
        level = estimate.back if level is None else level
        yy, xx = np.ogrid[:image.shape[0], :image.shape[1]]
        weight = np.zeros(image.shape)
        for x, y, a in matches:
            np.maximum(weight, np.clip(3.5-np.hypot(xx-x, yy-y)/a, 0., 1.), out=weight)
        support = gaussian_filter((~bad).astype(float), 10.)
        # A bright stellar core otherwise raises the continuum estimate even
        # under nearby faint stars. Limit its influence before smoothing.
        bounded = np.minimum(image-level, 6.*estimate.rms)
        blurred = gaussian_filter(np.where(bad, 0., bounded).astype(float), 10.)
        excess = np.divide(blurred, support, where=support >= .9, out=np.zeros_like(blurred))
        level = np.asarray(level + np.maximum(excess, 0.)*weight, dtype=np.float32)
    if level is None:
        return estimate, dict(report, knots=0)
    back = np.where(bad, estimate.back, level)
    spatial = replace(estimate.spatial_background, background_map=back)
    return replace(estimate, back=back, spatial_background=spatial,
                   level_summary=float(np.median(back[~bad])),
                   level_definition="median of the experimental illumination over usable pixels"), dict(
                       report, knots=len(matches))


def residual_noise(image, excluded, estimate, report, *, mesh=64):
    """Test noise after subtracting a well-supported smooth sky.

    A steep gradient can dominate raw mesh scatter. Require a large
    discrepancy with the short-range scatter and independent support for
    the new RMS. Retain the level, validity mask and previous raw receipt.
    """
    if (report.get("reason") != "applied" or report.get("plane") or report.get("knots")
            or not report.get("wing_refit") or report["tile_support"] < .8
            or report["min_region"] < .5 or estimate.noise_status != "measured"
            or estimate.spatial_background is None or estimate.rms_summary is None):
        return estimate, "no_support"
    short = report["noise"]
    if not np.isfinite(short) or short <= 0 or estimate.rms_summary < 1.5*short:
        return estimate, "consistent"
    bad = excluded | ~np.isfinite(image)
    invalid = estimate.spatial_background.invalid_mask
    if invalid is not None:
        bad |= invalid
    if bad.all():
        return estimate, "no_support"
    residual = np.subtract(image, estimate.back, where=~bad, out=np.zeros_like(estimate.back))
    refit = pm.python_sep_variant_background(residual, {"bad_pixel": bad}, "masked_local_v2_8",
                                              {"bw": mesh, "bh": mesh}, method=METHOD)
    if (refit.noise_status != "measured" or refit.rms_summary is None
            or not .75*short <= refit.rms_summary <= 1.25*short):
        return estimate, "residual_disagrees"
    more = refit.spatial_background.invalid_mask
    if more is not None and (more & ~bad).any():
        return estimate, "changed_support"
    rms = np.where(bad, estimate.rms, np.maximum(short, refit.rms)).astype(np.float32)
    if not np.isfinite(rms[~bad]).all():
        return estimate, "invalid_refit"
    spatial = replace(estimate.spatial_background, rms_map=rms)
    return replace(estimate, rms=rms, spatial_background=spatial, rms_summary=float(np.median(rms[~bad])),
                   rms_definition="residual mesh RMS with short-range noise floor",
                   noise_source="experimental_residual_mesh"), "refitted"
