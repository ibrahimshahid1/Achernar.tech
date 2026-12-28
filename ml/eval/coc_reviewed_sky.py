"""Offline composition of the public cloud classifier and a review screen.

The score is a development ranking statistic. Only the selected outer-fold
fit matching the RGB checkpoint is appropriate for replay. No device, model
registry or production detector is called from this module.
"""
from __future__ import annotations

import numpy as np

from ml.eval import coc_obstruction_screen as obs, coc_sensor_texture as texture, coc_sky_report as sky

REPEATS = ("duplicate", "near_duplicate", "response_copy")


def _probability(features, fit):
    x = np.array(features, dtype=float)
    model = fit["model"]
    center, scale, coef = (np.asarray(model[k], dtype=float) for k in ("center", "scale", "coef"))
    if (x.ndim != 1 or x.shape != center.shape or x.shape != scale.shape or coef.shape != (len(x)+1,)
            or not all(np.isfinite(t).all() for t in (x, center, scale, coef)) or not (scale > 0).all()):
        raise ValueError("Unusable review fit")
    return float(obs.predict(x, model))


def assess(view, features, status, spec):
    """Use only verified prior texture. The other route scores present RGB."""
    if (view is None or not view["visible"] or features["status"] != status
            or (features["persistence"] is not None) != (status == "paired")):
        raise ValueError("Unusable exposure")
    if (len(view["rgb_features"]) != len(obs.FEATURES)
            or len(features["appearance"]) != len(texture.APPEARANCE)
            or (status == "paired" and len(features["persistence"]) != len(texture.PERSISTENCE))):
        raise ValueError("Incompatible camera features")
    x = list(view["rgb_features"]) + list(features["appearance"])
    fits = spec["fits"]
    paired = status == "paired" and fits["persistence"] is not None
    if paired:
        x.extend(features["persistence"])
    model = "persistence" if paired else "appearance"
    score = _probability(x, fits[model])
    # The combined policy uses one training-set cutoff across both routes.
    cut = float(spec["cuts"]["persistence"])
    if not 0 <= score <= 1 or not 0 <= cut <= 1:
        raise ValueError("Invalid review score or threshold")
    return dict(score=score, cutoff=cut, review=score > cut, model=model)


def warnings(view, features, status, spec):
    """Let current RGB and history availability veto a texture-based release."""
    x = list(view["rgb_features"])
    u = x + list(features["appearance"]) + [float(status == "paired")]
    result = {}
    for key, vec in (("rgb", x), ("eligible_only", u)):
        score = _probability(vec, spec["fits"][key])
        cutoff = float(spec["cuts"][key])
        if not 0 <= score <= 1 or not 0 <= cutoff <= 1:
            raise ValueError("Invalid review score or threshold")
        result[key] = dict(score=score, cutoff=cutoff, review=score > cutoff)
    return result


def decision(view, features, status, spec, *, hold_repeats=True, preserve_warnings=False):
    """Keep labels for diagnosis. Fail closed on unsupported numerical reports."""
    if view is None or 10*view["blocked"] > 3*view["support"]:
        return dict(screen=None, **sky.report(view))
    try:
        screening = assess(view, features, status, spec)
        if preserve_warnings:
            screening["warnings"] = warnings(view, features, status, spec)
            screening["review"] |= any(v["review"] for v in screening["warnings"].values())
    except (ValueError, KeyError, TypeError, OverflowError, FloatingPointError):
        screening = None
    report = sky.report(view, review=screening is not None and screening["review"])
    if view and view["visible"] and screening is None:
        report["abstain"].append("unavailable_review_model")
    if hold_repeats and status in REPEATS:
        report["abstain"].append("suspected_repeat")
    if report["abstain"]:
        report["estimate"] = None
    return dict(screen=screening, **report)


def classify(model, head, now, roi, spec, previous=None, *, predecessor_id=None, link=None,
             current_head=None, preserve_warnings=False):
    """Caller owns a paired capture index and the matching public calibration."""
    labels, trace = sky.classify(model, head, now, roi, previous, predecessor_id=predecessor_id,
                                 current_head=current_head, link=link)
    features = None
    if trace["camera"] and "obstruction" not in trace["report"]["abstain"]:
        try:
            use_previous = trace["history"] == "paired"
            features = texture.image_features(now, previous if use_previous else None, predecessor_id, roi, link)
            if not use_previous:
                features["status"] = trace["history"]
        except (ValueError, RuntimeError, TypeError, FloatingPointError):
            pass
    report = decision(trace["camera"], features, trace["history"], spec,
                      preserve_warnings=preserve_warnings)
    return labels, dict(trace, report=report)
