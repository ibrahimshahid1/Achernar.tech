"""Development A8/A9 measurement comparison, without invoking a held-out suite."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from . import annular_aperture, aperture_shapes, integrated_profile, metrics, profile_sweeps, sky_support
from . import python_methods as pm, run_benchmark as bench, scenarios
from .acceptance import evaluate as rules
from .smooth_sky import METHOD, adjust, residual_noise


MESH_WIDTHS = (16, 32, 64, 128)
# Separate optical/noise realizations, with the same public scenario equations.
REPEATS = (1726432001, 1726432037, 1726432061)
STRESS = (1726432801, 1726432819, 1726432861)
BASE = "python_sep__n1g1"


def development_frames():
    for case in scenarios.PRE_EXISTING_SCENARIOS:
        yield scenarios.build_scenario(case)
    for name in scenarios.PRE_EXISTING_SWEEPS:
        yield from scenarios.SWEEPS[name]().frames


def refine_widths(image, bad, result):
    """Compare shape policies on exactly the accepted stars and crops.

    Trust fractional pixels only for a supported hollow source. For a compact
    single source separately try a centered pixel-integrated fit with enough
    signal and small residuals in detector noise units. Keep the original
    measurement on any refusal. Do not change detection or the quality gate.
    """
    meas, sky = result["measurement"], result["estimate"]
    counts = Counter()
    if not meas["accepted"]:
        return result, result, result, counts
    invalid = sky.spatial_background.invalid_mask
    excluded = bad if invalid is None else bad | invalid
    ring, optical, sampled = [], [], []
    compact_fits, annular_fits = [], []
    for index, star in enumerate(meas["accepted"]):
        def distance(c):
            return np.hypot(c["x"]-star["x"], c["y"]-star["y"])

        ring.append(star)
        optical.append(star)
        sampled.append(star)
        # Regrouped SEP children have a joint extent and center. Only the
        # candidate passed to the gate can reproduce the original crop.
        parents = [c for c in meas["focus_candidates"] if distance(c) < .01
                   and c["family_size"] == star["family_size"]]
        if len(parents) != 1:
            raise ValueError("Cannot identify a unique accepted focus region")
        parent = parents[0]
        cut = profile_sweeps.star_crop(parent, *image.shape[::-1])
        if excluded[cut].any():
            raise ValueError("Accepted crop includes invalid detector support")
        crop = (image[cut], sky.back[cut], sky.rms[cut])
        aperture = aperture_shapes.paired_hfr(*crop)
        whole = aperture["whole"]["hfr_px"]
        if not profile_sweeps.clean_hfr(whole) or abs(whole-star["hfr_px"]) > .0002:
            raise ValueError("Original accepted HFR did not reproduce")
        width = annular_aperture.selective_width(*crop, star["hfr_px"], aperture)
        if width["applied"]:
            ring[-1] = sampled[-1] = optical[-1] = dict(star, hfr_px=width["hfr_px"])
            annular_fits.append(index)
            counts["ring"] += 1
        elif star.get("family_size", 1) == 1 and star["hfr_px"] <= 5:
            fit = integrated_profile.fit_profile(*crop, sampled=True)
            if (fit["reason"] is None and fit["fitted_snr"] >= 30
                    and fit["reduced_chi2"] <= 1.5
                    and distance(dict(x=fit["center_xy"][0]+cut[1].start,
                                      y=fit["center_xy"][1]+cut[0].start)) <= .75):
                optical[-1] = dict(star, hfr_px=fit["hfr_px"])
                if fit["sampled_hfr_px"] is not None:
                    sampled[-1] = dict(star, hfr_px=fit["sampled_hfr_px"])
                    compact_fits.append(index)
                else:
                    counts["truncated_model"] += 1
                counts[fit["model"]] += 1
            else:
                counts["declined_fit"] += 1
        else:
            counts["whole"] += 1

    def revised(stars):
        center = float(np.median([s["hfr_px"] for s in stars]))
        return dict(result, measurement=dict(meas, accepted=stars, frame_hfr_median_px=center))

    resolved = dict(revised(sampled), compact_fits=compact_fits, annular_fits=annular_fits)
    return revised(ring), revised(optical), resolved, counts


def detection_trial(frame, mesh, *, refit_noise):
    """Return current, level-only, proposed and supported extractions, without labels."""
    args = {"bw": mesh, "bh": mesh}
    current = pm.run_python_method(METHOD, frame, args)
    if current["measurement"]["detection"]["status"] == "failed":
        raise ValueError(f"Initial extraction failed on {frame.id}")
    initial = current["estimate"]
    bad = pm.variant_unusable_mask(frame.image, frame.masks)
    sky, info = adjust(frame.image, bad, initial, current["measurement"]["candidates"] or [], mesh=mesh)

    def extract(estimate):
        new = pm.detect_and_gate(frame.image, frame.masks, estimate, pm.variant_star_gates(METHOD),
                                 saturation_adu=frame.metadata.get("saturation_adu"))
        if new["detection"]["status"] == "failed":
            raise ValueError(f"Extraction failed on {frame.id}")
        return dict(estimate=estimate, measurement=new)

    alternative = current if sky is initial else extract(sky)
    fixed = proposal = alternative
    if refit_noise:
        refit, info["noise_fit"] = residual_noise(frame.image, bad, sky, info, mesh=mesh)
        if refit is not sky:
            proposal = extract(refit)
            ok, info["rms_support"] = sky_support.confirm(
                frame.image, bad, current["measurement"], alternative["measurement"],
                refit, proposal["measurement"])
            if ok:
                alternative = proposal
            else:
                info["noise_fit"] = "vetoed"
    return current, fixed, proposal, alternative, info


def measure(frame, mesh=64, *, refit_noise=False):
    """Calculate all alternatives without using truth arrays or scenario identifiers."""
    base = pm.run_python_method(BASE, frame, {"bw": mesh, "bh": mesh})
    current, _, _, alternative, info = detection_trial(frame, mesh, refit_noise=refit_noise)
    bad = pm.variant_unusable_mask(frame.image, frame.masks)
    ring, optical, sampled, methods = refine_widths(frame.image, bad, alternative)
    return dict(v1=base, current=current, fitted=alternative, ring=ring, optical=optical, sampled=sampled), dict(
        info, widths=methods)


def score(frame, result):
    est, meas = result["estimate"], result["measurement"]
    if est.status == "failed" or meas["detection"]["status"] == "failed":
        raise ValueError(f"Estimator failed on {frame.id}")
    detection = meas["detection"]["status"] == "completed"
    levels = est.level_status == "measured"
    accepted, hfr = meas.get("n_accepted"), meas.get("frame_hfr_median_px")
    stages = dict(background=dict(status="completed" if levels else "unsupported"),
                  detection=meas["detection"].copy(),
                  hfr=bench.hfr_stage(frame, detection, accepted, hfr, "no valid widths"))
    scored = bench.score(frame, stages, est.back if levels else None, None,
                         meas.get("candidates"), meas.get("accepted"), hfr)
    values = rules._a8_values(dict(detection_ran=detection, metrics=scored,
                                   status="completed" if detection else "unsupported"))
    b = scored.get("background", {})
    return dict(a8=values, detection=detection, accepted=accepted, hfr=hfr,
                under=b.get("bias_median_under_sources_adu"), rmse=b.get("rmse_adu"))


def noise_profile(frame, estimate):
    """Evaluate a measured noise map on supported simulated sky pixels only."""
    if (estimate.noise_status != "measured" or frame.noise_std_sky is None
            or not frame.metadata.get("noise_scoreable", True)):
        return None
    valid = ~pm.variant_unusable_mask(frame.image, frame.masks)
    if estimate.spatial_background is not None and estimate.spatial_background.invalid_mask is not None:
        valid &= ~estimate.spatial_background.invalid_mask
    valid &= np.isfinite(frame.noise_std_sky) & (frame.noise_std_sky > 0)
    if not valid.any():
        return None
    predicted = estimate.rms_map(frame.image.shape)
    if not np.isfinite(predicted[valid]).all():
        raise ValueError("Nonfinite RMS on valid support")
    stats = metrics.noise_map_metrics(predicted, frame.noise_std_sky, valid)
    ratio = predicted[valid].astype(float) / frame.noise_std_sky[valid]
    return dict(stats, below_80pct=float((ratio < .8).mean()), above_125pct=float((ratio > 1.25).mean()))


def entry(frame, mesh=64, *, refit_noise=False):
    if frame.metadata.get("split", "dev") != "dev":
        raise ValueError("Development images only")
    if mesh not in MESH_WIDTHS:
        raise ValueError("Expected a development mesh width")
    if not frame.image.size:
        return dict(name=frame.id, seed=frame.metadata.get("seed"), mesh=mesh,
                    inputs=frame.input_hashes(), info=dict(reason="empty_geometry", knots=0),
                    skipped=True, arms={})
    results, info = measure(frame, mesh, refit_noise=refit_noise)
    return dict(name=frame.id, seed=frame.metadata.get("seed"), inputs=frame.input_hashes(),
                noise={k: noise_profile(frame, results[k]["estimate"]) for k in ("v1", "current", "sampled")},
                mesh=mesh, info=info, arms={k: score(frame, v) for k, v in results.items()})


def compare(rows, method):
    """Report every regression, including support lost on a previously measured field."""
    criteria = Path(__file__).parent/"acceptance"/"synthetic-v2.json"
    tests = next(c for c in json.loads(criteria.read_text())["criteria"] if c["id"] == "A8")
    errors = []
    num, skipped = 0, []
    for row in rows:
        if row.get("skipped"):
            skipped.append(row["name"])
            continue
        before = row["arms"]["v1"]["a8"]
        after = row["arms"][method]["a8"]
        for spec in map(rules.parse_compare, tests["compare"]):
            key = spec["metric"]
            if key in before:
                num += 1
                if key not in after or not rules.compare(spec, after[key], before[key]):
                    errors.append(dict(frame=row["name"], seed=row["seed"], criterion=key, baseline=before[key],
                                       candidate=after.get(key)))
    return dict(method=method, comparisons=num, failures=errors, skipped=skipped,
                status="not_evaluable" if num == 0 else "failed" if errors else "passed")


def mesh_report(rows, method, widths, *, expected=None):
    """Missing references are unevaluable. Losing a known measurement fails."""
    failures, missing = [], []
    seen = set()
    for row in rows:
        if row["mesh"] not in widths:
            continue
        key = row["name"], row["seed"], row["mesh"]
        if key in seen:
            raise ValueError("Repeated mesh comparison")
        seen.add(key)
        if row.get("skipped"):
            missing.append(key)
            continue
        a, b = (row["arms"].get(k, {}).get("under") for k in ("v1", method))
        if a is None or not np.isfinite(a):
            missing.append(key)
        elif b is None or not np.isfinite(b) or abs(b) > abs(a):
            failures.append(dict(frame=row["name"], mesh=row["mesh"], seed=row["seed"],
                                 v1=a, candidate=b if b is not None and np.isfinite(b) else None))
    if expected is not None:
        if seen - expected:
            raise ValueError("Unexpected mesh inputs")
        missing.extend(sorted(expected-seen))
    status = "failed" if failures else "not_evaluable" if not seen or missing else "passed"
    return dict(comparisons=len(seen) - sum(k in seen for k in missing),
                missing=missing, status=status, failures=failures)


def expected_mesh(seeds, widths, suffix=""):
    return {("mesh_"+name+suffix, seed, width) for name in scenarios.MESH_STUDY_FOOTPRINTS
            for seed in seeds for width in widths}


def complete_mesh_metrics(rows, method):
    """Only aggregate a full panel of finite, paired measurements."""
    for row in rows:
        for arm in ("v1", method):
            values = row["arms"].get(arm, {})
            if any(values.get(key) is None or not np.isfinite(values[key]) for key in ("under", "rmse")):
                return False
    return bool(rows)


def study(out, *, refit_noise=False):
    out.mkdir(exist_ok=False, parents=True)
    core, mesh, extra = [], [], []
    with (out/"rows.jsonl").open("x") as f:
        def log(frame, dest, width=64):
            row = entry(frame, width, refit_noise=refit_noise)
            dest.append(row)
            print(json.dumps(row, allow_nan=False), file=f, flush=True)

        for frame in development_frames():
            log(frame, core)
        for seed in (301, *REPEATS):
            for frame in scenarios.mesh_study_fields(seed):
                for width in MESH_WIDTHS:
                    log(frame, mesh, width)
        for seed in REPEATS:
            for build in (scenarios.extended_emission, scenarios.steep_ridge_background,
                          scenarios.amp_glow_corner, scenarios.curved_bowl, scenarios.crowded_field):
                log(build(seed=seed), extra)
    report = dict(dev_only=True, runtime_eligible=False, refit_noise=refit_noise,
                  core=len(core), mesh=len(mesh), extra=len(extra),
                  illumination=Counter(r["info"]["reason"] for r in core),
                  knots=[r["name"] for r in core if r["info"]["knots"]])
    for method in ("current", "fitted", "ring", "optical", "sampled"):
        values = dict(a8=compare(core, method), extra=compare(extra, method))
        for label, cases in (("a9", [r for r in mesh if r["seed"] == 301]),
                             ("other_seeds", [r for r in mesh if r["seed"] != 301])):
            seeds = (301,) if label == "a9" else REPEATS
            values[label] = {k: mesh_report(cases, method, widths, expected=expected_mesh(seeds, widths))
                             for k, widths in (("default", (64,)), ("all_widths", MESH_WIDTHS))}
        report[method] = values
    (out/"summary.json").write_text(json.dumps(report, allow_nan=False, indent=2)+"\n")


def changed_illumination(frame):
    """Reuse signal and noise while varying the known simulated background."""
    h, w = frame.image.shape
    y, x = np.mgrid[:h, :w]
    u, v = x/w, y/h
    radius2 = (u-.38)**2 + (v-.57)**2
    flat = np.full((h, w), 1000.)
    slope = 100*(u-v)
    for tag, level in (("rational", flat/(1+.4*radius2)**2+slope),
                       ("gaussian", flat*np.exp(-.67*radius2)+slope),
                       ("glow", flat+190*np.exp(-70*radius2)), ("flat", flat)):
        yield tag, replace(frame, id=frame.id+"_"+tag, description=tag+" illumination",
                           image=np.asarray(frame.image-frame.background+level, np.float32),
                           background=np.asarray(level, np.float32))


def stress(out, seeds=STRESS, *, refit_noise=False):
    out.mkdir(exist_ok=False, parents=True)
    groups = {}
    with (out/"rows.jsonl").open("x") as f:
        def log(tag, frame, mesh=64):
            row = entry(frame, mesh, refit_noise=refit_noise)
            groups.setdefault(tag, []).append(row)
            print(json.dumps(dict(source=tag, **row), allow_nan=False), file=f, flush=True)

        for seed in seeds:
            for build in (scenarios.vignetting_radial, scenarios.amp_glow_corner, scenarios.crowded_field,
                          scenarios.curved_bowl, scenarios.steep_ridge_background, scenarios.extended_emission):
                log("extra", build(seed=seed))
            for frame in scenarios.mesh_study_fields(seed):
                for width in MESH_WIDTHS:
                    log("mesh", frame, width)
                for tag, perturbed in changed_illumination(frame):
                    log(tag, perturbed)
    report = dict(dev_only=True, runtime_eligible=False, refit_noise=refit_noise, seeds=seeds)
    for method in ("v1", "current", "sampled"):
        values = dict(a8=compare(groups["extra"], method))
        for tag in ("mesh", "rational", "gaussian", "glow", "flat"):
            rows = groups.get(tag, [])
            widths = MESH_WIDTHS if tag == "mesh" else (64,)
            expected = expected_mesh(seeds, widths, "" if tag == "mesh" else "_"+tag)
            comparison = mesh_report(rows, method, widths, expected=expected)
            if not comparison["missing"] and complete_mesh_metrics(rows, method):
                comparison.update(
                    rmse_increase=sum(r["arms"][method]["rmse"] > r["arms"]["v1"]["rmse"] for r in rows),
                    median_absolute_bias=float(np.median([abs(r["arms"][method]["under"]) for r in rows])),
                    illumination=Counter(r["info"]["reason"] for r in rows),
                    knots=sum(r["info"]["knots"] for r in rows))
            values[tag] = comparison
        report[method] = values
    (out/"summary.json").write_text(json.dumps(report, allow_nan=False, indent=2)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--stress", action="store_true")
    cli.add_argument("--refit-noise", action="store_true", help="Estimate the RMS after sky subtraction")
    args = cli.parse_args()
    (stress if args.stress else study)(args.out, refit_noise=args.refit_noise)
