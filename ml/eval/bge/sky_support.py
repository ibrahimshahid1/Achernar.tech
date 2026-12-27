"""A development veto on lowering extraction RMS outside a supported stellar field.

The detector still reports the raw objects from a single SEP extraction.
If even one added peak is incompatible, fall back on the entire image.
"""
from __future__ import annotations

import numpy as np

from . import metrics


def matches(new, old):
    points = [(s["x"], s["y"]) for s in new]
    anchors = [(s["x"], s["y"]) for s in old]
    return {i for i, _, _ in metrics.match_greedy(points, anchors, [metrics.MATCH_MIN_PX]*len(old))}


def moments(image, invalid, estimate, center, radius):
    """Central concentration and two components of ellipticity, on detector pixels."""
    x, y = center["x"], center["y"]
    u, v, side = round(x), round(y), int(np.ceil(2.5*radius))
    if min(u, v, image.shape[0]-v-1, image.shape[1]-u-1) < side:
        return None
    cut = np.s_[v-side:v+side+1, u-side:u+side+1]
    if invalid[cut].any():
        return None
    yy, xx = np.mgrid[cut]
    dx, dy = (xx-x)/radius, (yy-y)/radius
    r = np.hypot(dx, dy)
    signal = image[cut].astype(float)-estimate.back[cut]
    noise = estimate.rms[cut].astype(float)
    if not (np.isfinite(signal).all() and np.isfinite(noise).all() and (noise > 0).all()):
        return None
    # Approximate overlapping edge pixels with one-pixel ramps. These
    # features are checks on morphology, not photometric measurements.
    inner = np.clip((1.-r)*radius+.5, 0., 1.)
    outer = np.clip((2.5-r)*radius+.5, 0., 1.)
    core = np.clip((.5-r)*radius+.5, 0., 1.)
    den = np.sum(outer*signal)
    half = np.sum(inner*signal)
    # A very uncertain aperture cannot certify a new peak.
    if den <= 10.*np.linalg.norm(outer*noise) or half <= 0:
        return None
    # The quadrupoles retain elongation and direction. The uncertainty
    # propagates independent sky noise, holding size and centroid fixed.
    # This is a consistency heuristic, not a fitted confidence interval.
    weight = outer*np.exp(-.5*r*r)
    size = np.sum(weight*r*r*signal)
    if size <= 0 or core.sum() <= 0:
        return None
    q = np.stack((dx*dx-dy*dy, 2*dx*dy))*weight
    shape = (q*signal).sum(axis=(1, 2))/size
    error = np.sqrt(((q*noise)**2).sum(axis=(1, 2)))/size
    center_ratio = np.sum(core*signal)/half * (inner.sum()/core.sum())
    values = np.array([half/den, center_ratio, *shape, *error])
    return values if np.isfinite(values).all() else None


def confirm(image, invalid, original, fixed, estimate, proposed):
    """Require the new peaks to resemble previously accepted stars in this exposure."""
    if any(m["detection"]["status"] != "completed" for m in (original, fixed, proposed)):
        return False, dict(reason="missing_extraction")
    domain = estimate.spatial_background.invalid_mask
    if domain is not None:
        invalid = invalid | domain
    raw, used = proposed["candidates"] or [], proposed["accepted"] or []

    def shared(candidates, key):
        return matches(candidates, original[key] or []) & matches(candidates, fixed[key] or [])

    common = shared(used, "accepted")
    known = shared(raw, "candidates")
    extra = [s for i, s in enumerate(raw) if i not in known]
    extra.extend(s for i, s in enumerate(used) if i not in common)
    meta = dict(added=len(extra))
    if not extra:
        return True, dict(meta, reason="same_support")
    prior = [used[i] for i in sorted(common)
             if used[i].get("family_size") == 1 and 0 < used[i]["hfr_px"] <= 5.]
    meta["anchors"] = len(prior)
    if len(prior) < 3:
        return False, dict(meta, reason="few_anchors")
    radius = float(np.median([s["hfr_px"] for s in prior]))

    def measure(s):
        return moments(image, invalid, estimate, s, radius)

    ref = [c for s in prior if (c := measure(s)) is not None]
    if len(ref) < 3:
        return False, dict(meta, reason="invalid_reference")
    typical = np.median(ref, axis=0)
    if not .25 < typical[0] < 1. or typical[1] <= 1.:
        return False, dict(meta, reason="noncentral_reference")
    scatter = 1.4826*np.median(np.abs(np.asarray(ref)-typical), axis=0)
    for candidate in extra:
        v = measure(candidate)
        if v is None:
            return False, dict(meta, reason="no_aperture")
        if not .75 <= v[0]/typical[0] <= 1.25:
            return False, dict(meta, reason="different_concentration")
        uncertainty = np.hypot(v[4:], scatter[2:4])
        if np.any(np.abs(v[2:4]-typical[2:4]) > 4.*uncertainty):
            return False, dict(meta, reason="different_shape")
    return True, dict(meta, reason="consistent")
