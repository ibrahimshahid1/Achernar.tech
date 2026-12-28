"""Fresh synthetic A9 and broad-pupil experiments with independent darks."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import json

import numpy as np
from . import glow_calibration as calibration
from . import glow_pupils, metrics, profile_sweeps, pupil_search, pupil_study, python_methods as pm
from . import scenarios as sc, smooth_sky, smooth_study as sky


SEEDS = {"design": tuple(range(1828011101, 1828011105)), "validation": tuple(range(1828011401, 1828011413))}
DRAWS = 2
GROUP_DARKS = 8
MESH = 64


def scene_glow(shape, seed):
    """Simulate a detector pattern and an independently recorded offset master."""
    rng = np.random.default_rng([seed, 1718])
    y, x = np.indices(shape, dtype=float)
    h, w = shape
    x0, y0 = rng.uniform(.33, .44) * w, rng.uniform(.48, .59) * h
    angle = rng.uniform(0, np.pi)
    ratio = rng.uniform(.75, 1.0)
    radius = rng.uniform(32, 55)
    amplitude = rng.uniform(150, 245)
    dx, dy = rng.uniform(8, 17, 2) * rng.choice([-1, 1], 2)
    scale = rng.choice([0.75, 1.25])

    def shape_at(cx, cy):
        a = ((x - cx) * np.cos(angle) + (y - cy) * np.sin(angle)) / radius
        b = ((y - cy) * np.cos(angle) - (x - cx) * np.sin(angle)) / (radius * ratio)
        return np.asarray(amplitude * np.exp(-0.5 * (a**2 + b**2)), dtype=np.float32)

    science = shape_at(x0, y0)
    master = scale * shape_at(x0 - dx, y0 - dy)
    return science, master, dict(shift_xy=[float(dx), float(dy)], amplitude=float(1 / scale))


def stream_masters(signal, seed):
    """Two new sets of independent eight-frame dark means with read noise."""
    rng = np.random.default_rng([seed, 733])
    return [np.asarray(512.0 + signal + rng.normal(0.0, 10.0, (GROUP_DARKS, *signal.shape)).mean(axis=0),
                       dtype=np.float32) for _ in range(2)]


def read_draw(seed, draw, shape):
    return np.random.default_rng([seed, 315, draw]).standard_normal(shape, dtype=np.float32)


def observe(base, background, noise, *, mask=None, signal=None, photon=False):
    source = base.source_image if signal is None else signal
    expected = background + source
    if photon:
        rms = np.sqrt(10**2 + 0.35 * np.maximum(background - 1000, 0))
        total = np.sqrt(rms**2 + 0.35 * np.maximum(source, 0))
    else:
        rms = total = np.full(expected.shape, 10.0, dtype=np.float32)
    masks = base.masks if mask is None else dict(base.masks, bad_pixel=mask)
    image = np.asarray(expected + noise * total, dtype=np.float32)
    return replace(base, image=image, background=background, source_image=source, noise_std=total,
                   noise_std_sky=rms, masks=masks)


def _estimate_arms(frame, pattern, fixed, matched):
    args = {"bw": MESH, "bh": MESH}
    masks = frame.masks
    bad = pm.variant_unusable_mask(frame.image, masks)
    v1 = pm.run_python_method(sky.BASE, frame, args)
    _, _, _, existing, _ = sky.detection_trial(frame, MESH, refit_noise=True)
    baseline = existing["estimate"]
    invalid = baseline.spatial_background.invalid_mask if baseline.spatial_background is not None else None
    if invalid is not None:
        bad |= invalid
    level, _, report = calibration.fit_level(frame.image, bad, pattern)
    # Fixed subtraction reproduces the earlier dark experiment's level fit.
    # Restore both estimates to the original ADU system before extracting on
    # the identical image, mask, RMS map and saturation metadata.
    def fixed_level(master):
        corrected = replace(frame, image=np.where(bad, frame.image, frame.image - master))
        _, _, _, result, _ = sky.detection_trial(corrected, MESH, refit_noise=False)
        estimate = result["estimate"]
        return estimate.back + master if estimate.level_status == "measured" else None

    def with_level(level):
        estimate = calibration.replace_level(baseline, level, bad)
        if estimate is baseline:
            return existing
        result = pm.detect_and_gate(frame.image, masks, estimate, pm.variant_star_gates(smooth_sky.METHOD),
                                    saturation_adu=frame.saturation_adu)
        return dict(estimate=estimate, measurement=result)

    return dict(v1=v1, existing=existing, fixed_dark=with_level(fixed_level(fixed)),
                matched_dark=with_level(fixed_level(matched)), calibrated=with_level(level)), report


def _sky_score(frame, result):
    estimate, measurement = result["estimate"], result["measurement"]
    if estimate.status == "failed" or measurement["detection"]["status"] == "failed":
        raise RuntimeError(f"Estimator error on {frame.id}")
    bad = pm.variant_unusable_mask(frame.image, frame.masks)
    invalid = estimate.spatial_background.invalid_mask if estimate.spatial_background is not None else None
    if invalid is not None:
        bad |= invalid
    under, _ = metrics.source_masks(frame.source_image, frame.footprint_noise(), ~bad)
    bias = rmse = rms = None
    if estimate.level_status == "measured" and (~bad).any():
        residual = np.asarray(estimate.back, dtype=float) - frame.scoring_background()
        bias = float(np.median(residual[under & ~bad])) if (under & ~bad).any() else None
        rmse = float(np.sqrt(np.mean(residual[~bad] ** 2)))
    if estimate.noise_status == "measured" and (~bad).any():
        rms = float(np.median(estimate.rms_map(frame.image.shape)[~bad] / frame.noise_std_sky[~bad]))
    truth = [q.to_json() for q in frame.sources]
    focus = metrics.hfr_metrics(measurement["accepted"] or [], truth)
    raw = metrics.detection_metrics(measurement["candidates"] or [], truth, frame.width, frame.height,
                                    frame.source_image, frame.footprint_noise())
    return dict(under_adu=bias, rmse_adu=rmse, rms_ratio=rms,
                focus=focus["n_matched"], focus_extra=focus["n_unmatched_accepted"],
                focus_width_bias=focus.get("clean_rel_bias_median"), raw=raw["n_matched"],
                raw_extra=raw["false_detections"], raw_fragments=raw["fragments_on_sources"])


def background_rows(seed, signal, pattern, fixed, matched, blank, params):
    for base in sc.mesh_study_fields(seed):
        flat = np.full(base.image.shape, 1000.0, dtype=np.float32)
        for draw in range(DRAWS):
            noise = read_draw(seed, draw, base.image.shape)
            for group, level in [("flat", flat), ("glow", flat + signal)]:
                frame = observe(base, level, noise)
                arms, diagnostics = _estimate_arms(frame, pattern, fixed, matched if group == "glow" else blank)
                yield dict(layout=seed, draw=draw, group=group, footprint=base.metadata["footprint"],
                           inputs=frame.input_hashes(), registration=params, diagnostics=diagnostics,
                           arms={k: _sky_score(frame, value) for k, value in arms.items()})


def pupils(seed, shape):
    """Different brightness, pupil radius, vanes, seeing and off-axis shapes."""
    h, w = shape
    rng = np.random.default_rng([seed, 1569])
    outer = rng.uniform(28, 43)
    seeing = rng.uniform(1.15, 1.8)
    obstruction = rng.uniform(.25, .36)
    vane_angle = rng.uniform(0, np.pi / 2)
    brightness = rng.permutation(np.geomspace(rng.uniform(48000, 85000), 7.0e5, 12))
    stars = []
    for i, flux in enumerate(brightness):
        x = (i % 4 + 0.5) * w / 4 + rng.uniform(-6.5, 6.5)
        y = (i // 4 + 0.5) * h / 3 + rng.uniform(-6.5, 6.5)
        cx, cy = (x - w / 2) / w, (y - h / 2) / h
        radius = outer * rng.uniform(.96, 1.04)
        psf = sc._pupil_psf(radius, obstruction, seeing, 4, 0.012, vane_angle,
                            modulation=min(0.35, 0.65 * np.hypot(cx, cy)),
                            modulation_angle_rad=np.arctan2(cy, cx), hole_offset_px=(cx * radius * .22, cy * radius * .22))
        stars.append((x, y, float(flux), psf))
    return sc._v2_frame("dev-glow-pupils", "Synthetic Newtonian pupils with uneven brightness", seed, 0,
                        sc.SPLIT_DEV, "dev-glow-pupils", stars, {}, w, h)


def _pupil_score(frame, found, glow_sites):
    audit = pupil_study.audit(frame, found)
    n_true = len(frame.sources)
    good = [j for _, j, center_error, width_error in audit["width"] if center_error <= 1.5 and abs(width_error) <= .10]
    return dict(truth=n_true, matched=audit["matched"], extra=audit["miss"],
                glow_truth=int(glow_sites.sum()), glow_matched=sum(bool(glow_sites[j]) for j in audit["ids"]),
                accurate=len(good), glow_accurate=sum(bool(glow_sites[j]) for j in good),
                ids=audit["ids"], accurate_ids=good, widths=audit["width"])


def _pupil_arms(frame, pattern, fixed, matched):
    bad = pm.variant_unusable_mask(frame.image, frame.masks)
    level, _, report = calibration.fit_level(frame.image, bad, pattern)
    calibrated = frame.image if level is None else np.where(bad, frame.image, frame.image - level)
    images = {"raw": frame.image, "fixed_dark": np.where(bad, frame.image, frame.image - fixed),
              "calibrated": calibrated, "matched_dark": np.where(bad, frame.image, frame.image - matched)}
    return images, bad, report


def pupil_rows(seed, glow, pattern, fixed, matched, blank_dark):
    base = pupils(seed, glow.shape)
    h, w = base.image.shape
    yy, xx = np.ogrid[:h, :w]
    gradient = (1000.0 + .04 * (xx - w / 2) - .06 * (yy - h / 2)).astype(np.float32)
    bad = np.zeros(glow.shape, dtype=bool)
    cx, cy = round(base.sources[5].x), round(base.sources[5].y)
    bad[max(0, cy - 42) : cy + 42, cx + 17 : cx + 25] = True
    bad[18:22, 19:31] = True
    blank = replace(base, source_image=np.zeros(glow.shape, dtype=np.float32), sources=[])
    optical_ridge = (90 * np.exp(-0.5 * ((xx - .5 * w + .32 * (yy - .5 * h)) / 22) ** 2)).astype(np.float32)
    pupil_groups = (
        ("glow", base, gradient + glow, None, None, matched),
        ("glow_masked", base, gradient + glow, bad, None, matched),
        ("flat", base, np.full(glow.shape, 1000.0, dtype=np.float32), None, None, blank_dark),
        ("optical_ridge", base, gradient + optical_ridge, None, None, blank_dark),
        ("blank_glow", blank, gradient + glow, None, None, matched),
        ("blank_ridge", blank, gradient + glow + optical_ridge, bad, None, matched),
        ("star_shaped_shells", blank, gradient + glow, None, base.source_image, matched),
        ("coincident_optical_glow", base, gradient + glow, None, None, blank_dark),
    )
    bright_glow = glow >= 0.15 * glow.max()
    glow_reference = {}
    for group, template, level, bad_pixels, impostor, current_dark in pupil_groups:
        glow_sites = []
        for q in template.sources:
            disk = (xx - q.x) ** 2 + (yy - q.y) ** 2 <= q.psf["r_out_px"] ** 2
            glow_sites.append(float(bright_glow[disk].mean()) >= .25)
        glow_sites = np.asarray(glow_sites, dtype=bool)
        exposures = []
        for draw in range(DRAWS):
            f = observe(template, level, read_draw(seed, draw, glow.shape), mask=bad_pixels, signal=impostor, photon=True)
            images, mask, report = _pupil_arms(f, pattern, fixed, current_dark)
            images["oracle_background"] = np.where(mask, f.image, f.image - level)
            exposures.append((f, images, mask, report))

        def row(draw, frame, images, mask, reports, inputs):
            catalogs = {method: pupil_search.detect(image, mask) for method, image in images.items()}
            weak_tests = {}
            for method in ("raw", "calibrated", "matched_dark"):
                strong, count = catalogs[method]
                extended, tested = glow_pupils.recover(images[method], mask, strong)
                catalogs[method + "_peers"] = extended, count
                weak_tests[method + "_peers"] = tested
            original = catalogs["raw"][0]
            revised, proposed = catalogs["calibrated_peers"]
            catalogs["supplemented"] = glow_pupils.supplement(original, revised), proposed
            weak_tests["supplemented"] = weak_tests["calibrated_peers"]
            arms = {name: dict(_pupil_score(frame, found, glow_sites), proposals=proposed,
                               weak_tested=weak_tests.get(name, 0),
                               catalog_hash=sha256(json.dumps(found, sort_keys=True, allow_nan=False).encode()).hexdigest())
                    for name, (found, proposed) in catalogs.items()}
            hashes = {name: row["catalog_hash"] for name, row in arms.items()}
            if group == "glow":
                glow_reference[draw] = inputs, hashes
            if group in ("star_shaped_shells", "coincident_optical_glow"):
                previous_inputs, previous_hashes = glow_reference[draw]
                shared = (hashes if group == "star_shaped_shells" else
                          [name for name in hashes if not name.startswith("matched_dark")])
                if inputs != previous_inputs or any(hashes[name] != previous_hashes[name] for name in shared):
                    raise ValueError("Relabeled control changed the shared measurements")
            return dict(layout=seed, draw=draw, group=group, footprint="newtonian", inputs=inputs,
                        diagnostics=reports, arms=arms)

        for draw, (frame, images, mask, report) in enumerate(exposures):
            yield row(draw, frame, images, mask, report, [frame.input_hashes()])
        first, second = exposures
        stack = {m: (first[1][m] + second[1][m]) * np.float32(0.5) for m in first[1]}
        if not all(v[3]["reason"] in ("plane", "dark_and_plane") for v in exposures):
            stack["calibrated"] = stack["raw"]
        yield row("stack", first[0], stack, first[2] | second[2], [v[3] for v in exposures],
                  [v[0].input_hashes() for v in exposures])


def summary(rows, track):
    cohorts = defaultdict(list)
    for row in rows:
        group = row["group"]
        label = row["footprint"] if track == "background" else "stack" if row["draw"] == "stack" else "single"
        cohorts[f"{group}/{label}"].append(row)

    def median(numbers):
        return float(np.median(numbers)) if numbers else None

    out = {}
    for label, subset in sorted(cohorts.items()):
        methods = {}
        for method in subset[0]["arms"]:
            measurements = [row["arms"][method] for row in subset]
            if track == "background":
                compared = [row for row in subset if row["arms"]["v1"]["under_adu"] is not None]
                supported = [row for row in compared if row["arms"][method]["under_adu"] is not None]
                errors = [row["arms"][method]["under_adu"] for row in supported]
                delta = [abs(row["arms"][method]["under_adu"]) - abs(row["arms"]["v1"]["under_adu"])
                         for row in supported]
                pairs = defaultdict(list)
                for row, error in zip(supported, delta, strict=True):
                    pairs[row["layout"]].append(error)
                keys = ("focus", "focus_extra", "raw", "raw_extra", "raw_fragments")
                stats = dict(median_abs_adu=median([abs(e) for e in errors]), median_signed_adu=median(errors),
                             median_rmse_adu=median([r["rmse_adu"] for r in measurements if r["rmse_adu"] is not None]),
                             median_rms_ratio=median([r["rms_ratio"] for r in measurements if r["rms_ratio"] is not None]),
                             median_abs_focus_width_bias=median([abs(r["focus_width_bias"]) for r in measurements
                                                                  if r["focus_width_bias"] is not None]),
                             strict_losses=sum(d > 0 for d in delta) + len(compared) - len(supported),
                             missing_candidate=len(compared) - len(supported), compared=len(compared),
                             worst_delta_adu=max(delta) if delta else None,
                             by_layout_delta_adu={s: float(np.mean(d)) for s, d in sorted(pairs.items())})
            else:
                keys = ("truth", "matched", "extra", "glow_truth", "glow_matched", "accurate", "glow_accurate",
                        "proposals", "weak_tested")
                pairs = defaultdict(Counter)
                for row in subset:
                    before, after = row["arms"]["raw"], row["arms"][method]
                    delta = pairs[row["layout"]]
                    delta.update({"added": len(set(after["ids"]) - set(before["ids"])),
                                  "lost": len(set(before["ids"]) - set(after["ids"])),
                                  **{k: after[k] - before[k] for k in ("matched", "accurate", "glow_accurate", "extra")}})
                stats = dict(median_abs_width_error=median([abs(w[3]) for r in measurements for w in r["widths"]]),
                             fields_with_extra=sum(r["extra"] > 0 for r in measurements),
                             fields_with_three=sum(r["matched"] >= 3 for r in measurements),
                             fields_with_three_accurate=sum(r["accurate"] >= 3 for r in measurements),
                             paired_by_layout=dict(pairs))
            methods[method] = dict(stats, **{k: sum(r[k] for r in measurements) for k in keys})
        reports = [report for row in subset for report in (row["diagnostics"] if isinstance(row["diagnostics"], list)
                                                            else [row["diagnostics"]])]
        out[label] = dict(frames=len(subset), layouts=len({r["layout"] for r in subset}),
                          fits=dict(Counter(r["reason"] for r in reports)), methods=methods)
    return out


def run(out, track, stage):
    out.mkdir(parents=True, exist_ok=False)
    modules = (calibration, glow_pupils, metrics, profile_sweeps, pupil_search, pupil_study, pm, sc, smooth_sky, sky)
    source_paths = [Path(__file__), *(Path(x.__file__) for x in modules)]

    def hashes():
        return {p.name: profile_sweeps.sha(p) for p in source_paths}

    protocol = dict(stage=stage, track=track, dev_only=True, runtime_eligible=False, seeds=SEEDS[stage], draws=DRAWS,
                    dark_groups=2, darks_per_group=GROUP_DARKS, sources=hashes(), mesh=MESH)
    profile_sweeps.dump(out / "protocol.json", protocol)
    rows_path = out / "rows.jsonl"
    rows = []
    with rows_path.open("x") as stream:
        for seed in SEEDS[stage]:
            shape = sc.DEFAULT_HEIGHT, sc.DEFAULT_WIDTH
            glow, dark, params = scene_glow(shape, seed)
            a, b = stream_masters(dark, seed)
            pattern = calibration.dark_pattern(a, b, np.zeros(shape, dtype=bool))
            if pattern is None:
                raise RuntimeError("Synthetic dark masters disagree")
            contemporaneous = stream_masters(glow, seed + 40_021)
            dark_blank = stream_masters(np.zeros_like(glow), seed + 41_117)

            def normalized(pair):
                mean = (pair[0] + pair[1]) / 2
                return mean - np.median(mean)

            fixed, matched, blank = (normalized(pair) for pair in ((a, b), contemporaneous, dark_blank))
            case_rows = (background_rows(seed, glow, pattern, fixed, matched, blank, params) if track == "background"
                         else pupil_rows(seed, glow, pattern, fixed, matched, blank))
            calibration_inputs = {name: [sc.sha256_array(v) for v in values] for name, values in
                                  [("offset", (a, b)), ("matched_glow", contemporaneous), ("matched_blank", dark_blank)]}
            for row in case_rows:
                row["dark_inputs"] = calibration_inputs
                rows.append(row)
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            print(f"{track} layout {seed} complete", flush=True)
    if hashes() != protocol["sources"]:
        raise RuntimeError("Source changed during the experiment")
    report = dict(track=track, stage=stage, cohorts=summary(rows, track), rows=profile_sweeps.sha(rows_path),
                  protocol=profile_sweeps.sha(out / "protocol.json"))
    profile_sweeps.dump(out / "summary.json", report)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--track", choices=("background", "pupils"), required=True)
    parser.add_argument("--stage", choices=tuple(SEEDS), default="design")
    args = parser.parse_args()
    run(args.out, args.track, args.stage)


if __name__ == "__main__":
    main()
