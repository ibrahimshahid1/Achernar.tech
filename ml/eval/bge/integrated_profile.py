"""Offline fit of compact stars using detector-integrated light profiles.

The fitter sees only a candidate crop and sky/noise estimates. An optional
local plane models diffuse flux in an already accepted crop. No star
finding, gate changes, operational fallback or generated labels.
"""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import groupby
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy import ndimage, optimize

from . import aperture_shapes as aperture


_LOG2 = math.log(2.)
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(4)
_DX, _DY = (a.ravel() * .5 for a in np.meshgrid(_NODES, _NODES))
_AREA = np.outer(_WEIGHTS, _WEIGHTS).ravel() * .25
# Midpoint directions in the fitted ellipse's first quadrant.
_THETA = (np.arange(64) + .5) * (math.pi / 128.)
_HALF_WINDOW = 10


def _model(params, x, y):
    """Integrated pixel means and their analytic Jacobian.

    u,v = upper triangular transform of the centered detector coordinates.
    r² = u² + v² equals 1 along the half-maximum ellipse. Log diagonals
    keep it positive definite and avoid an undefined angle at circularity.
    x,y already include the quadrature nodes of each unit square.
    """
    log_peak, cx, cy, log_a, log_b, shear = params[:6]
    a, b = math.exp(log_a), math.exp(log_b)
    dx, dy = x - cx, y - cy
    u, v = a * dx + shear * dy, b * dy
    r2 = u*u + v*v
    if len(params) == 6:
        light = np.exp(log_peak - _LOG2 * r2)
        slope = -2 * _LOG2 * light
    else:
        beta = math.exp(params[6])
        k = math.expm1(_LOG2 / beta)
        z = k * r2
        log_profile = -beta * np.log1p(z)
        light = np.exp(log_peak + log_profile)
        slope = -2 * beta * k * light / (1 + z)
    values = light @ _AREA
    du, dv = slope * u, slope * v
    columns = [values, -a * (du @ _AREA), -(shear * du + b * dv) @ _AREA,
               (du * dx * a) @ _AREA, (dv * v) @ _AREA, (du * dy) @ _AREA]
    if len(params) == 7:
        dlog = log_profile + _LOG2 * (k + 1) * r2 / (1 + z)
        columns.append((light * dlog) @ _AREA)
    return values, np.column_stack(columns)


def _profile_radius(params):
    """Circular HFR of the continuous fitted profile, including its wings.

    In the isotropic model plane the direction is uniform. An inverse
    transform maps each unit direction to a physical length in pixels.
    """
    a, b = np.exp(params[3:5])
    singular = np.linalg.svd([[a, params[5]], [0., b]], compute_uv=False)
    major, minor = 1 / singular[::-1]
    length2 = (major * np.cos(_THETA))**2 + (minor * np.sin(_THETA))**2

    def missing(r):
        if len(params) == 6:
            return np.exp(-_LOG2 * r*r / length2).mean() - .5
        beta = math.exp(params[6])
        k = math.expm1(_LOG2 / beta)
        return np.power(1 + k * r*r / length2, 1 - beta).mean() - .5

    radius = optimize.brentq(missing, 0., 4 * major)
    return float(radius), float(2 * major), float(minor / major)


def _solve(start, lower, upper, x, y, signal, noise, basis=None):
    # scipy calls fun then jac at the same parameter vector.
    cache = None

    def residual(p):
        nonlocal cache
        values, jac = _model(p, x, y)
        jac = jac / noise[:, None]
        error = (values - signal) / noise
        if basis is not None:
            # The plane is linear and has a fixed weighted design. Eliminating
            # it at each step projects both residual and Jacobian identically.
            jac -= basis @ (basis.T @ jac)
            error -= basis @ (basis.T @ error)
        cache = p.copy(), jac
        return error

    def derivative(p):
        if cache is None or not np.array_equal(cache[0], p):
            residual(p)
        return cache[1]

    return optimize.least_squares(residual, start, jac=derivative, bounds=(lower, upper),
                                  max_nfev=32, x_scale="jac")


def _sampled_radius(params, x, y, half_window):
    """Half of the fitted total flux, spread uniformly over each detector pixel.

    Use the analytic total, including light beyond the modeled square. Refuse
    a crossing that requires pixels outside that square. This diagnostic is
    distinct from the continuous optical radius and the measured aperture.
    """
    log_peak, cx, cy, log_a, log_b = params[:5]
    total = math.pi * math.exp(log_peak - log_a - log_b)
    if len(params) == 6:
        total /= _LOG2
    else:
        beta = math.exp(params[6])
        total /= math.expm1(_LOG2/beta) * (beta - 1.)
    side = 2 * half_window + 1
    pixels, _ = _model(params, x, y)
    offsets = (cx - x[0].mean(), cy - y[0].mean())
    cap = min(*offsets, *(side - 1 - c for c in offsets)) + .5
    disk = aperture._SignedDisk(pixels.reshape(side, side), *offsets)

    def difference(radius):
        return disk.flux_parts(radius)[0] - .5 * total

    if cap <= 0 or difference(cap) < 0:
        return None
    return float(optimize.brentq(difference, 0., cap, xtol=aperture.RADIUS_TOL))


def fit_profile(crop, level, sigma, *, sampled=False, fit_plane=False):
    """Fit a single centered compact candidate, using scalar sky/noise or two maps.

    hfr_px is the continuous circular half-light radius in detector pixels.
    Refusals leave hfr_px null and retain diagnostics. No aperture fallback
    occurs inside this function and its center is separate from the focus gate.
    Set sampled=True to also compute sampled_hfr_px on a successful fit.
    fit_plane includes three nuisance parameters for a local pedestal and
    gradient. The residual plane is relative to level at the integer crop
    center, with slopes in ADU/pixel. Its flux never enters either radius.
    """
    result = dict(hfr_px=None, reason=None, center_xy=None, model=None)

    def refuse(reason):
        return dict(result, reason=reason)

    data = np.asarray(crop, dtype=np.float32)
    if data.ndim != 2 or min(data.shape) < 2*_HALF_WINDOW + 1:
        return refuse("invalid_geometry")
    if np.ndim(level) == np.ndim(sigma) == 0:
        sky = np.full(data.shape, float(level))
        noise = np.full(data.shape, float(sigma))
    else:
        sky = np.asarray(level, dtype=np.float32).astype(float)
        noise = np.asarray(sigma, dtype=np.float32).astype(float)
        if sky.shape != data.shape or noise.shape != data.shape:
            return refuse("invalid_geometry")
    if not np.isfinite(data).all():
        return refuse("nonfinite_crop")
    if not (np.isfinite(sky).all() and np.isfinite(noise).all() and np.all(noise > 0)):
        return refuse("invalid_sky_or_noise")
    signal = data.astype(float) - sky
    if not (signal > 3 * noise).any():
        return refuse("no_positive_core")
    # Locate the dominant peak conservatively. A rim, strong neighbor or
    # displaced source cannot seed a new point fit away from the candidate.
    smooth = ndimage.gaussian_filter(signal / noise, 1.)
    iy, ix = np.unravel_index(np.argmax(smooth), data.shape)
    cy, cx = (n // 2 for n in data.shape)
    if math.hypot(ix - cx, iy - cy) > 4:
        return refuse("off_center_peak")
    side = _HALF_WINDOW
    region = np.s_[cy-side:cy+side+1, cx-side:cx+side+1]
    signal, noise = signal[region].ravel(), noise[region].ravel()
    y, x = np.mgrid[region]
    basis = None
    if fit_plane:
        design = np.column_stack([np.ones(signal.size), x.ravel()-cx, y.ravel()-cy])
        basis, triangular = np.linalg.qr(design / noise[:, None], mode="reduced")
    x, y = x.reshape(-1, 1) + _DX, y.reshape(-1, 1) + _DY
    peak = float(signal.max())
    if peak <= 0:
        return refuse("no_positive_core")
    lower = [math.log(peak)-3, cx-4, cy-4, math.log(.15), math.log(.15), -2.]
    upper = [math.log(peak)+3, cx+4, cy+4, math.log(2.5), math.log(2.5), 2.]
    start = [math.log(peak), ix, iy, math.log(.7), math.log(.7), 0.]
    gaussian = _solve(start, lower, upper, x, y, signal, noise, basis)
    if not gaussian.success:
        return refuse("fit_failed")
    moffat = _solve([*gaussian.x, math.log(3.)], [*lower, math.log(1.5)],
                     [*upper, math.log(16.)], x, y, signal, noise, basis)
    if not moffat.success:
        return refuse("fit_failed")
    # Require a 9-unit improvement in weighted squared residuals to spend
    # the extra wing-shape parameter. This is a heuristic model choice.
    delta = float(2 * (gaussian.cost - moffat.cost))
    fit = moffat if delta > 9. else gaussian
    p = fit.x
    radius, fwhm, ratio = _profile_radius(p)
    snr = float(np.linalg.norm(fit.jac[:, 0]))
    dof = signal.size - p.size
    if fit_plane:
        light, _ = _model(p, x, y)
        remainder = basis.T @ ((signal - light) / noise)
        result["residual_plane"] = np.linalg.solve(triangular, remainder).tolist()
        dof -= 3
    chi2 = float(2 * fit.cost)
    result.update(model="moffat" if p.size == 7 else "gaussian",
                  beta=math.exp(p[6]) if p.size == 7 else None, axis_ratio=ratio,
                  major_fwhm_px=fwhm, center_xy=p[1:3].tolist(), fitted_snr=snr,
                  delta_chi2=delta, reduced_chi2=chi2 / dof,
                  evaluations=gaussian.nfev + moffat.nfev)
    if snr < 10.:
        return refuse("weak_signal")
    if fit.active_mask.any() or fwhm * ratio < 1. or ratio < .4:
        return refuse("unsupported_shape")
    if 2 * radius > side + .5 - max(abs(p[1] - cx), abs(p[2] - cy)):
        return refuse("insufficient_wings")
    if chi2 > dof + 4 * math.sqrt(2 * dof) + (.1 * snr)**2:
        return refuse("model_mismatch")
    if sampled:
        result["sampled_hfr_px"] = _sampled_radius(p, x, y, side)
    return dict(result, hfr_px=radius)


def _crops(profile, phases, draws, seed):
    """Recover the exact exposures underlying the aperture comparison.

    The existing generator returns measurements without images. Replay its
    known sky and paired read draws, checking both photometry arms before
    admitting a crop. Neither source parameters nor labels reach fit_profile.
    """
    rows = aperture.trials([profile], phases, draws, seed)
    n = profile.side
    yy, xx = np.indices((n, n))
    sky = (930. + .1*xx - .15*yy).astype(np.float32)
    rng = np.random.default_rng(np.random.SeedSequence([seed, *profile.name.encode()]))
    fields = rng.normal(0., aperture.READ_SIGMA, size=(draws, n, n))
    for (dx, dy), group in groupby(rows, key=lambda row: row["phase_xy_px"]):
        source = aperture.render(profile, n/2 + dx, n/2 + dy)
        for row in group:
            field = fields[row["draw"]] if row["condition"] in ("read", "weak") else 0.
            image = (sky + row["flux_adu"] * source + field).astype(np.float32)
            sigma = np.full_like(sky, row["core_sigma_adu"])
            check = aperture.paired_hfr(image, sky, sigma)
            if any(row[k][v] != check[k][v] for k in aperture.ARMS for v in check[k]):
                raise AssertionError(f"aperture replay changed for {row['id']}")
            yield row, image, sky, sigma


def trials(profiles=aperture.PROFILES, phases=range(len(aperture.PHASES)),
           draws=3, seed=aperture.SEED):
    """Generate identical paired crops with all three outcomes and no substitutions."""
    for profile in profiles:
        for row, image, level, noise in _crops(profile, phases, draws, seed):
            start = perf_counter()
            fit = fit_profile(image, level, noise)
            fit["elapsed_ms"] = (perf_counter() - start) * 1000.
            if fit["reason"] is None:
                for target in ("optical", "sampled"):
                    fit[target + "_error"] = fit["hfr_px"] / row[target + "_hfr_px"] - 1.
                dx, dy = row["phase_xy_px"]
                center = (profile.side/2 + dx, profile.side/2 + dy)
                fit["center_error_px"] = math.dist(fit["center_xy"], center)
            yield dict(row, fit=fit)


_METHODS = (*aperture.ARMS, "fit")


def _comparison(rows, methods, target):
    errors = {m: np.array([r[m][target + "_error"] for r in rows]) for m in methods}
    out = {m: aperture._errors(e) for m, e in errors.items()}
    after = np.abs(errors["fit"])
    for method in methods:
        if method == "fit":
            continue
        before = np.abs(errors[method])
        delta = after - before
        out["vs_" + method] = dict(
            gained_10pct=int(((after < .1) & (before >= .1)).sum()),
            lost_10pct=int(((before < .1) & (after >= .1)).sum()),
            improved=int((delta < -1e-6).sum()), worsened=int((delta > 1e-6).sum()),
            tied=int((np.abs(delta) <= 1e-6).sum()),
            worst_regressions=[rows[i]["id"] for i in np.argsort(-delta)[:3] if delta[i] > 1e-6],
        )
    return out


def _phase_spans(rows, methods):
    groups = {}
    for r in rows:
        groups.setdefault((r["profile"], r["condition"], r["draw"]), []).append(r)
    complete = [g for g in groups.values()
                if {tuple(r["phase_xy_px"]) for r in g} == set(aperture.PHASES)]
    spans = {m: np.array([np.ptp([r[m]["hfr_px"] for r in g]) for g in complete])
             for m in methods}
    return dict(complete=len(complete),
                median_span_px={m: float(np.median(s)) if complete else None
                                for m, s in spans.items()},
                smaller_fit_span_vs={m: int((spans["fit"] < s).sum())
                                     for m, s in spans.items() if m != "fit"})


def summarize(rows):
    """Report fit-only coverage, strict joint pairs and explicit fallback policies.

    A fallback may only remeasure an already valid reference aperture. A fit
    refusal always preserves that reference and cannot improve its coverage.
    """
    jointly_valid = [r for r in rows if all(r[m]["reason"] is None for m in _METHODS)]
    fits = [r["fit"] for r in rows if r["fit"]["reason"] is None]
    out = dict(
        attempted=len(rows), valid={m: sum(r[m]["reason"] is None for r in rows) for m in _METHODS},
        refused=dict(Counter(r["fit"]["reason"] for r in rows if r["fit"]["reason"])),
        accepted_models=dict(Counter(f["model"] for f in fits)),
        optical_all_fits=aperture._errors([f["optical_error"] for f in fits]),
        joint=len(jointly_valid),
        optical=_comparison(jointly_valid, _METHODS, "optical"),
        sampled=_comparison(jointly_valid, _METHODS, "sampled"),
        attempted_sweeps=len({(r["profile"], r["condition"], r["draw"]) for r in rows}),
        joint_phase=_phase_spans(jointly_valid, _METHODS),
        fallback={},
    )
    for arm in aperture.ARMS:
        selected = []
        fallback_count = 0
        for r in rows:
            if r[arm]["reason"] is not None:
                continue
            if r["fit"]["reason"] is not None:
                r = dict(r, fit=r[arm])
                fallback_count += 1
            selected.append(r)
        out["fallback"][arm] = dict(
            eligible=len(selected), kept_reference=fallback_count, remeasured=len(selected)-fallback_count,
            optical=_comparison(selected, (arm, "fit"), "optical"),
            phase=_phase_spans(selected, (arm, "fit")),
        )
    return out


def run(out, seed=aperture.SEED, draws=3):
    """Write the controlled optical development run into a fresh directory."""
    if draws < 1:
        raise ValueError("at least one noise draw required")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    rows = list(trials(draws=draws, seed=seed))
    elapsed = [r["fit"]["elapsed_ms"] for r in rows]
    report = dict(
        schema="integrated-profile-dev-1", seed=seed, noise_draws=draws,
        numpy_version=np.__version__, scipy_version=scipy.__version__,
        design="aperture_shapes paired exposures plus an independently centered fit on each crop",
        fit="Gaussian or Moffat, elliptical, fixed sky, detector-integrated GL4x4, 21x21 window",
        targets={"optical": "Continuous total light about true photocenter",
                 "sampled": "Uniform-pixel noiseless HFR inside crop cap"},
        fallback="Use fit only on a valid reference, keeping that reference on refusal",
        attempted=len(rows), aperture_replay_agreements=len(rows),
        fit_elapsed_ms=dict(median=float(np.median(elapsed)), p95=float(np.quantile(elapsed, .95)),
                            max=float(max(elapsed)), total=float(sum(elapsed))),
        by_condition={}, by_profile={}, by_family={},
    )
    for condition in ("ideal", "core_threshold", "read", "weak"):
        group = [r for r in rows if r["condition"] == condition]
        report["by_condition"][condition] = summarize(group)
        for key in ("profile", "family"):
            report["by_" + key][condition] = {
                name: summarize([r for r in group if r[key] == name])
                for name in sorted({r[key] for r in group})
            }
    (out / "summary.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    with (out / "trials.jsonl").open("w") as stream:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=stream)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Fresh development output directory")
    parser.add_argument("--seed", type=int, default=aperture.SEED)
    parser.add_argument("--draws", type=int, default=3)
    args = parser.parse_args()
    report = run(args.out, args.seed, args.draws)
    for condition, group in report["by_condition"].items():
        print(condition, group["joint"], "/", group["attempted"], "joint",
              "optical within 10% (whole, fractional, fit)",
              *(group["optical"][m]["within_10pct"] if group["joint"] else 0 for m in _METHODS))


if __name__ == "__main__":
    main()
