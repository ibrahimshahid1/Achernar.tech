"""Associate already accepted focus measurements with independently resolved pupils.

Original SEP coordinates and sampled widths are preserved in the baseline.
No replacement can add a star to a field. A centroid change alone measures
association. The radial branch also changes width and may merge fragments.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from ml.labels import psf_measure as psf

from . import profile_sweeps, pupil_search, python_methods, smooth_study


def aperture_centers(image, excluded, result):
    """Reconstruct the 3-sigma HFR centroid and the gate's annulus centroid."""
    m = result["measurement"]
    estimate = result["estimate"]
    core, ring = [], []
    for star in m["accepted"] or []:
        parents = [
            p
            for p in m["focus_candidates"]
            if p["family_size"] == star["family_size"]
            and np.hypot(p["x"] - star["x"], p["y"] - star["y"]) < 0.01
        ]
        if len(parents) != 1:
            raise ValueError("Ambiguous accepted source")
        cut = profile_sweeps.star_crop(parents[0], *image.shape[::-1])
        if excluded[cut].any():
            raise ValueError("Invalid focus aperture")
        level, rms = estimate.back[cut], estimate.rms[cut]
        flux = np.maximum(image[cut].astype(np.float64) - level - 3.0 * rms.astype(np.float64), 0.0)
        y, x = np.indices(flux.shape)
        total = psf._f64_sum(flux)
        if not np.isfinite(total) or total <= 0:
            raise ValueError("Missing HFR core")
        core.append(
            dict(
                star,
                x=psf._f64_sum(x * flux) / total + cut[1].start,
                y=psf._f64_sum(y * flux) / total + cut[0].start,
            )
        )
        if star["annulus_exempt"]:
            gate = psf.blend_gate(
                image[cut] - level, rms, python_methods.variant_star_gates(smooth_study.METHOD)
            )
            if not gate.exempt or not gate.annulus["passed"]:
                raise ValueError("Annulus exemption did not reproduce")
            cx, cy = gate.annulus["centre"]
            ring.append(dict(star, x=cx + cut[1].start, y=cy + cut[0].start))
        else:
            ring.append(star)
    return core, ring


def reconcile(original, fallback, pupils):
    """Compare center replacement alone and a common width per resolved rim.

    Require a broad measurement and exactly one compatible pupil. Skip any
    rim containing a narrow accepted source or sharing an observation with
    another rim. Keep the fallback center and original width on conflict.
    """
    if len(original) != len(fallback) or any(a["hfr_px"] != b["hfr_px"] for a, b in zip(original, fallback)):
        raise ValueError("Fallback may change only centers")
    positions = list(fallback)
    fitted = list(fallback)
    replaced = {}
    if len(pupils) < 3:
        return positions, fitted, replaced
    for p in pupils:
        if not np.isfinite([p["x"], p["y"], p["r"], p["hfr_px"]]).all() or min(p["hfr_px"], p["r"]) <= 0:
            raise ValueError("Invalid pupil")
    owners = defaultdict(list)
    conflicted = set()
    for i, a in enumerate(original):
        hits = [k for k, p in enumerate(pupils) if np.hypot(p["x"] - a["x"], p["y"] - a["y"]) <= p["r"]]
        if len(hits) != 1:
            conflicted.update(hits)
            continue
        k = hits[0]
        p = pupils[k]
        if a["hfr_px"] < 6 or not 0.30 <= a["hfr_px"] / p["hfr_px"] <= 1.5:
            conflicted.add(k)
        owners[k].append(i)
    for k, ids in owners.items():
        if k in conflicted:
            continue
        p = pupils[k]
        for i in ids:
            positions[i] = dict(original[i], x=p["x"], y=p["y"])
            fitted[i] = None
        # Preserve the first position in the rank order, never expand
        # the sample or count a duplicated center twice for the width.
        fitted[ids[0]] = dict(positions[ids[0]], hfr_px=p["hfr_px"])
        replaced[k] = ids
    return positions, [a for a in fitted if a is not None], replaced


def compare(image, bad, result):
    """No truth data, metadata or exposure history enters this step."""
    original = result["measurement"]["accepted"] or []
    if not original:
        return {k: [] for k in ("original", "core", "annulus", "exempt", "centers", "refit")}, {}
    excluded = np.asarray(bad, dtype=bool) | ~np.isfinite(image)
    invalid = result["estimate"].spatial_background.invalid_mask
    if invalid is not None:
        excluded = excluded | invalid
    core, annulus = aperture_centers(image, excluded, result)
    pupils, _ = pupil_search.detect(image, excluded)
    exempt = [c if a["annulus_exempt"] else a for c, a in zip(core, original, strict=True)]
    centers, refit, changes = reconcile(original, exempt, pupils)
    return dict(
        original=original, core=core, annulus=annulus, exempt=exempt, centers=centers, refit=refit
    ), changes
