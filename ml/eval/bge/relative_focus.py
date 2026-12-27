"""Post-hoc sensitivity to fractional width scatter on a locked 17×50 grid."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from . import metrics, paired_focus as paired, profile_sweeps as profiles
from . import recovery_compare, recovery_static, recovery_sweeps as study, traditional_focus as classic


def refit(frames, *, two_sided=False, regularized=False):
    """Fit a hyperbola in log width after the ordinary fit passes its gates.

    A five percent soft-L1 scale models roughly proportional measurement
    scatter. This is a sensitivity assumption, not a calibrated uncertainty.
    The two-sided diagnostic allows different defocus responses on either
    side of a shared minimum, with at most a factor of two between slopes.
    The optional prior treats each flank's log scale as a 0.1 standard
    deviation perturbation of a common scale. This is a sensitivity test.
    """
    if regularized and not two_sided:
        raise ValueError("Regularization requires two flanks")
    ordinary = classic.conventional_fit(frames, "hyperbola")
    if ordinary["best_position"] is None:
        return dict(best_position=None, reason=ordinary["reason"])
    medians = classic.station_medians(classic.station_columns(frames))
    x = np.asarray(list(medians), float)
    y = np.asarray(list(medians.values()), float)
    center, span = x.mean(), np.ptp(x)
    u = (x-center)/span
    initial = metrics.fit_hyperbola(u, y, max_iter=80)
    prior = np.array([initial["p0"], np.log(initial["a_px"]), np.log(initial["b_steps"])])
    if not np.isfinite(prior).all() or max(abs(prior[1:])) >= 20:
        return dict(best_position=None, reason="invalid_scale")
    if two_sided:
        prior = np.append(prior, prior[-1])

    def errors(params):
        position, height, left = params[:3]
        scale = np.where(u < position, left, params[-1]) if two_sided else left
        return height + np.log(np.hypot(1., (u-position)*np.exp(-scale))) - np.log(y)

    def residual(params):
        if not regularized:
            return errors(params)
        difference = (params[-1]-params[2]) / (.10*math.sqrt(2.))
        # The transformed component contributes exactly 0.5*(.05*d)^2
        # under scipy's soft-L1 objective at f_scale .05. It represents
        # a quadratic penalty. Never include it in the raw width R².
        penalty = .05*difference*math.sqrt(1.+.25*difference*difference)
        return np.append(errors(params), penalty)

    bounds = ([u.min()] + [-20.]*(len(prior)-1), [u.max()] + [20.]*(len(prior)-1))
    fit = least_squares(residual, prior, bounds=bounds,
                        loss="soft_l1", f_scale=.05, max_nfev=80)
    value, height, scale = fit.x[:3]
    if two_sided and abs(fit.x[-1]-scale) > math.log(2.):
        return dict(best_position=None, reason="inconsistent_slopes")
    prediction = np.exp(errors(fit.x)) * y if two_sided else metrics.hyperbola(
        u, math.exp(height), value, math.exp(scale))
    score = classic._r_squared(y, prediction)
    if (not fit.success or fit.active_mask.any() or np.count_nonzero(u < value) < 2
            or np.count_nonzero(u > value) < 2 or not np.isfinite(score) or score < .60):
        return dict(best_position=None, reason="inadequate_relative_fit")
    optimum = float(center + span*value)
    result = dict(best_position=math.floor(optimum+.5), reason=None, r_squared=score,
                  optimum=optimum, shift=optimum-ordinary["optimum"], a=math.exp(height), b=span*math.exp(scale))
    if two_sided:
        result["b_right"] = span*math.exp(fit.x[-1])
    return result


def landing(receipt, fit, guarded):
    value = fit["best_position"]
    why = fit["reason"]
    if guarded and value is not None and abs(fit["shift"]) > 12.5:
        value, why = None, "sensitive_to_objective"
    start = receipt["path"][0]
    path = classic.route(classic.route([start], receipt["positions"]), [start if value is None else value])
    return dict(frame_count=receipt["frame_count"], frame_ids=receipt["frame_ids"],
                positions=receipt["positions"], best_position=value, reason=why,
                path=path, travel=classic.travel(path))


def agreement(receipt, symmetric, asymmetric, *, allow_symmetric=False):
    """Require two model shapes to agree on this scan, with one optional fallback.

    Each input already combines any qualified width estimates. A new
    landing is computed on the original path, without charging an
    intermediate trip to either hypothetical endpoint.
    """
    if any(result["frame_ids"] != receipt["frame_ids"] for result in (symmetric, asymmetric)):
        raise ValueError("Curve fits used different acquisitions")
    a, b = symmetric["best_position"], asymmetric["best_position"]
    if a is None or (b is None and not allow_symmetric):
        target, reason = None, "missing_curve_support"
    elif b is None:
        target, reason = a, None
    elif abs(a - b) > 25:
        target, reason = None, "different_curve_minima"
    else:
        target, reason = (a+b+1)//2, None
    result = landing(receipt, dict(best_position=target, reason=reason), False)
    recovery_compare._check(result, receipt["path"][0], 51, 2100)
    return result


def run(original, measurements, output, *, two_sided=False):
    """Reproduce on paired_focus original/ and registered/ directories."""
    cache, hashes = {}, {}
    for row in classic.read_rows(original/"frame-cache.jsonl"):
        key = row["frame_id"]
        if key in cache or key != study.scenes.frame_key(row["field"], row["seed"], row["stage"],
                                                        row["position"], row["exposure"]):
            raise ValueError("Duplicate or inconsistent cache record")
        cache[key] = dict(frame_id=key, position=row["position"], **row["arms"]["whole"])
        hashes[key] = row["hashes"]
    scans = recovery_static._scans(measurements)
    required = {frame["frame_id"] for group in scans.values() for frame in group}
    audit = recovery_compare.audit_groups(measurements/"stages.jsonl", hashes, required)
    rows = []
    for item in classic.read_rows(original/"paired-sweeps.jsonl"):
        field, seed, delta = item["field"], item["seed"], item["offset"]
        registered = scans.pop((field, seed, delta))
        receipt = item["arms"]["static_17x50_hyperbola"]
        recovery_compare._check(receipt, profiles.START+delta, 51, 2100)
        if receipt["frame_ids"] != [r["frame_id"] for r in registered]:
            raise ValueError("Width comparisons used different exposures")
        first = [cache[k] for k in receipt["frame_ids"]]
        if any(a["position"] != b["position"] for a, b in zip(first, registered, strict=True)):
            raise ValueError("Positions do not match")
        if classic.conventional_fit(first, "hyperbola")["best_position"] != receipt["best_position"]:
            raise ValueError("Original fit changed")
        fits = [refit(stream, two_sided=two_sided) for stream in (first, registered)]
        names = ("asymmetric", "asymmetric_guard") if two_sided else ("relative", "conservative")
        decisions = {arm: paired.matched_grid(*(landing(receipt, fit, guarded) for fit in fits))
                     for arm, guarded in zip(names, (False, True), strict=True)}
        extra = {}
        if two_sided:
            symmetric = paired.matched_grid(*(landing(receipt, refit(stream), False)
                                              for stream in (first, registered)))
            for name, allow in (("agreement", False), ("symmetric_fallback", True)):
                decisions[name] = agreement(receipt, symmetric, decisions["asymmetric"],
                                            allow_symmetric=allow)
            regularized = [refit(stream, two_sided=True, regularized=True) for stream in (first, registered)]
            decisions["regularized"] = paired.matched_grid(*(landing(receipt, f, False) for f in regularized))
            extra["regularized_fits"] = regularized
        offset = study.scenes.FAMILIES[field].offset
        p0 = profiles.START+offset if offset is not None else None
        if item["p0_true"] != p0:
            raise ValueError("Scoring truth changed")
        rows.append(dict(field=field, seed=seed, offset=delta, fits=fits, **extra,
                         arms={k: study._score(r, p0) for k, r in decisions.items()}))
    if scans or not rows:
        raise ValueError("Expected complete paired grids")
    output.mkdir(exist_ok=False, parents=True)
    with (output/"paired.jsonl").open("x") as stream:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=stream)
    modules = (classic, metrics, paired, study, study.scenes, profiles, recovery_compare, recovery_static)
    sources = [original/"paired-sweeps.jsonl", original/"frame-cache.jsonl",
               measurements/"stages.jsonl", *[Path(m.__file__) for m in modules], Path(__file__)]
    summary = dict(dev_only=True, post_hoc=True, two_sided=two_sided, audit=audit,
                   sources={str(p): profiles.sha(p) for p in sources},
                   all=study._summary(rows))
    profiles.dump(output/"summary.json", summary)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--two-sided", action="store_true", help="Fit independent left and right scales")
    for arg in ("original", "measurements", "output"):
        cli.add_argument("--"+arg, type=Path, required=True)
    for arm, stats in run(**vars(cli.parse_args()))["all"].items():
        print(arm, stats["counts"], stats["within_12p5"])
