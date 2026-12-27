"""Development focus sweeps through Rust detection, gates and FocusAgent fits.

Prepare synthetic frames with the frozen BGE bridge. Measure matched field
crops offline, leaving the bridge's classical gates in charge of acceptance.
Fit each frame series with the Rust FocusAgent test bridge.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np

from ml.labels import psf_measure as psf
from . import aperture_shapes, bridge, metrics, scenarios


START = 10_000
STEP = 50


def position_grid(step):
    if type(step) is not int or step not in (25, 50):
        raise ValueError("Expected 25 or 50 motor steps between positions")
    return tuple(START + offset * step for offset in range(-3, 4))


POSITIONS = position_grid(STEP)
EXPOSURES = 3
WIDTH, HEIGHT = 192, 160
SEED = 1459447301
GAIN, READ_NOISE, PEDESTAL = 1.6, 4.4, 450.0
CENTERS = ((42, 34), (96, 40), (150, 41), (60, 116), (130, 113))
METHOD = "rust_sep__n28g4"
BASE_ARMS = ("whole", "fractional", "truth")
PROFILE_ARMS = ("integrated_blind", "integrated_classical_fallback")
SUPPORT_ARM = "whole_integrated_support"
CROP_TOL = 2e-4


@dataclass(frozen=True)
class Field:
    name: str
    family: str
    offset: int | None
    floor_px: float
    slope_px_per_step: float
    flux_adu: tuple[int, int]
    axis_ratio: float = 1.0
    obstruction: float = 0.0
    asymmetry: float = 0.0
    ridge: bool = False
    masks: bool = False


FIELDS = (
    Field("compact_gaussian", "gaussian", 16, 1.65, .036, (1600, 3800)),
    Field("moffat_bright", "moffat", -21, 2.95, .045, (2800, 6600)),
    Field("moffat_weak", "moffat", 19, 2.55, .026, (430, 1550)),
    Field("moffat_elongated", "moffat", -17, 2.60, .039, (2400, 4800), axis_ratio=.72),
    Field("pupil_obstructed", "pupil", 14, .30, .058, (14_000, 42_000), obstruction=.35),
    Field("pupil_asymmetric", "pupil", -24, .35, .064, (16_000, 47_000),
          obstruction=.46, asymmetry=.27),
    Field("moffat_masked_crossing", "moffat", 23, 2.70, .041, (1800, 5000),
          ridge=True, masks=True),
    Field("starless_masked_crossing", "starless", None, 0., 0., (0, 0), ridge=True, masks=True),
)


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def load(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def median(values):
    return float(np.median(values)) if len(values) else None


def clean_hfr(value):
    return value is not None and math.isfinite(value) and value > 0


def profile_parameters(field, position, seeing, angle, *, response_power=2.):
    delta = position - (START + field.offset)
    floor, spread = field.floor_px, field.slope_px_per_step * abs(delta)
    if response_power == 2.:
        width = math.hypot(floor, spread)
    elif 1. <= response_power <= 4.:
        width = (floor**response_power + spread**response_power)**(1./response_power)
    else:
        raise ValueError("Invalid defocus response power")
    if field.family == "gaussian":
        return dict(model="gaussian", sigma_px=width * seeing / math.sqrt(8 * math.log(2)))
    if field.family == "moffat":
        return dict(model="moffat", fwhm_px=width * seeing, beta=3.15,
                    axis_ratio=field.axis_ratio, angle_rad=angle)
    # Rotating the asymmetric pupil by pi through focus preserves its radial
    # scale while changing which side of the source has more light.
    theta = angle if delta >= 0 else angle + math.pi
    offset = .30 * field.asymmetry * field.slope_px_per_step * abs(delta)
    modulation = field.asymmetry * field.slope_px_per_step * abs(delta) / width
    return scenarios._pupil_psf(width, field.obstruction, .94 * seeing, 4, .015, angle,
                                modulation, theta, (offset * math.cos(theta), offset * math.sin(theta)))


def render_source(model, x, y, flux):
    if model["model"] != "moffat" or model["axis_ratio"] == 1:
        return scenarios.render_psf(model, x, y, flux)
    major = scenarios.moffat_alpha(model["fwhm_px"], model["beta"])
    minor = major * model["axis_ratio"]
    cos, sin = math.cos(model["angle_rad"]), math.sin(model["angle_rad"])
    radius = max(14., 6 * model["fwhm_px"])
    ix, iy, nx, ny = scenarios._bounds(x, y, radius)

    def intensity(dx, dy):
        u, v = dx * cos + dy * sin, -dx * sin + dy * cos
        return (1 + (u / major)**2 + (v / minor)**2)**(-model["beta"])

    pixels = scenarios._supersample(intensity, x, y, ix, iy, nx, ny, 8)
    return scenarios.Stamp(pixels * flux / pixels.sum(), ix, iy, radius)


def generate(seed=SEED, fields=FIELDS, *, step=STEP):
    yy, xx = np.indices((HEIGHT, WIDTH))
    x, y = xx - WIDTH / 2, yy - HEIGHT / 2
    base_sky = 152. + .13 * x - .09 * y - .0011 * (x * x + .8 * y * y)
    narrow_crossing = 250. * np.exp(-((x - .26 * y - 4.0) / 5.1)**2)
    narrow_crossing += 185. * np.exp(-((y + .44 * x + 6.0) / 6.4)**2)
    for field_index, field in enumerate(fields):
        layout = np.random.default_rng(np.random.SeedSequence([seed, field_index, 0]))
        angle = float(layout.uniform(.17, 1.35))
        offsets = layout.uniform(-.49, .49, (len(CENTERS), 2))
        fluxes = layout.uniform(*field.flux_adu, len(CENTERS))
        sky = base_sky + narrow_crossing if field.ridge else base_sky
        bad = (xx == 148) | ((yy == 77) & (xx >= 26) & (xx <= 169))
        truth_p0 = None if field.offset is None else float(START + field.offset)
        for position_index, position in enumerate(position_grid(step)):
            for draw in range(EXPOSURES):
                noise_seed = [seed, field_index, position_index, draw, 1]
                rng = np.random.default_rng(np.random.SeedSequence(noise_seed))
                # The sequences exercise stable placement, subpixel drift and
                # varying phases, each with independent photon and read draws.
                movement = (rng.normal(0, .07, 2) if draw == 0 else
                            np.array([.29, -.33]) + rng.normal(0, .10, 2) if draw == 1 else
                            rng.uniform(-.46, .46, 2))
                seeing = float(np.exp(rng.normal(0., .035)))
                source_image = np.zeros_like(sky)
                sources = []
                if field.family != "starless":
                    model = profile_parameters(field, position, seeing, angle)
                    for index, ((cx, cy), flux) in enumerate(zip(np.asarray(CENTERS) + offsets + movement, fluxes)):
                        stamp = render_source(model, float(cx), float(cy), float(flux))
                        center = scenarios.stamp_centroid(stamp) if field.family == "pupil" else (float(cx), float(cy))
                        truth, cap = scenarios.numerical_hfr(stamp, *center)
                        scenarios._paste(source_image, stamp)
                        analytic = scenarios.analytic_hfr(model) if field.axis_ratio == 1 else None
                        sources.append(scenarios.TruthSource(
                            index, float(cx), float(cy), float(flux), float(np.sum(stamp.data)), "star", model,
                            truth, cap, analytic, float(stamp.data.max()), float(stamp.radius)))
                    scenarios.assign_blend_groups(sources, 12.)
                    scenarios.mark_isolation(sources)
                photoelectrons = (sky + source_image) * GAIN
                analog = (rng.poisson(photoelectrons) + rng.normal(0., READ_NOISE, sky.shape)) / GAIN
                image = np.rint(PEDESTAL + analog)
                if field.masks:
                    image[bad] = 62000
                name = f"{field.name}_p{position}_e{draw}"
                metadata = dict(split="dev", generator_version="bge-profile-sweeps-v1", seed=seed,
                                sequence=draw, noise_seed=noise_seed, field=field.name, position=position,
                                p0_true=truth_p0, seeing_scale=seeing, tracking_offset_px=movement.tolist(),
                                saturation_adu=16000.)
                frame = scenarios._finish(
                    name, field.name, image, PEDESTAL + sky, np.sqrt(photoelectrons + READ_NOISE**2) / GAIN,
                    np.sqrt(sky * GAIN + READ_NOISE**2) / GAIN, source_image, sources, metadata,
                    masks={"bad_pixel": bad} if field.masks else None)
                yield frame


def prepare(output, binary, seed=SEED, fields=FIELDS, *, step=STEP):
    if not 0 < seed < 2**32:
        raise ValueError("Seed must be a positive 32-bit integer")
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists():
        raise FileExistsError("Choose a new output directory to preserve the existing frame manifest")
    binary = binary.resolve(strict=True)
    frames = list(generate(seed, fields, step=step))
    design = dict(seed=seed, size=[WIDTH, HEIGHT], positions=list(position_grid(step)), exposures=EXPOSURES,
                  start_position=START, step_size=step, fields=[asdict(f) for f in fields],
                  nominal_gain_e_per_adu=GAIN, read_noise_e=READ_NOISE, pedestal_adu=PEDESTAL,
                  background_method=METHOD, background_binary_sha256=sha(binary),
                  numpy_version=np.__version__, source_sha256=sha(Path(__file__)),
                  truth_definition="nominal optical defocus origin in motor steps; starless has no focus success",
                  comparison="fixed Rust accepted candidates and sky, field median of available widths; "
                             "integrated fallback substitutes classical for each refused star; no truth gating",
                  repeats="pooled fit uses all three exposures per position; separate fits by exposure sequence",
                  within_steps=[step / 4, step / 2],
                  synthetic_only=True)
    dump(output / "design.json", design)
    cases = bridge.write_inputs(frames, output)
    truth = {frame.id: dict(**frame.metadata, stars=[s.to_json() for s in frame.sources],
                            input_sha256=frame.input_hashes()) for frame in frames}
    dump(output / "truth.json", truth)
    manifest = bridge.write_methods_manifest(cases, output, [METHOD])
    receipt = bridge.run_binary_timed(str(binary), manifest.resolve(), (output / "detect").resolve(),
                                      output / "detect.log", timeout_s=180)
    dump(output / "detect-receipt.json", receipt)
    if receipt["returncode"] != 0:
        raise RuntimeError(f"Rust BGE bridge failed, see {output / 'detect.log'}")
    print(f"Frozen and processed {len(cases)} synthetic development frames in {output}", flush=True)


def star_crop(candidate, width, height):
    extent = max(candidate["xmax"] - candidate["xmin"] + 1, candidate["ymax"] - candidate["ymin"] + 1)
    span = int(np.clip(2 * extent, psf.FOCUS_CROP_MIN_PX, psf.FOCUS_CROP_MAX_PX))
    x, y, w, h = psf.rust_extract_crop(width, height, candidate["x"], candidate["y"], span)
    return np.s_[y:y+h, x:x+w]


def star_width(star, method):
    if method == "whole":
        return star["whole_px"], None
    key = "fractional" if method == "fractional" else "profile"
    width, reason = star[key]["hfr_px"], star[key]["reason"]
    if method == SUPPORT_ARM and reason is None and clean_hfr(width):
        return star["whole_px"], None
    return width, reason


def measured_arm(stars, method, truth):
    if method == "truth":
        widths = [star["hfr_true_px"] for star in truth if clean_hfr(star["hfr_true_px"])]
        return dict(hfr_px=median(widths), star_count=len(widths), refusals={}, fallback_stars=0)
    widths, reasons = [], Counter()
    fallback = 0
    for star in stars:
        width, reason = star_width(star, method)
        if not clean_hfr(width) or reason is not None:
            reasons[reason or "invalid_width"] += 1
            if method != "integrated_classical_fallback":
                continue
            width = star["whole_px"]
            fallback += 1
        widths.append(width)
    return dict(hfr_px=median(widths), star_count=len(widths), refusals=dict(reasons), fallback_stars=fallback)


def measure_frame(root, manifest, case, truth, profile_fit):
    stem = root / "detect" / f"{case['id']}__{METHOD}"
    raw = load(stem.with_suffix(".json"))
    if raw.get("error"):
        raise RuntimeError(f"{case['id']}: {raw['error']}")
    quality = raw["quality"]
    catalog = raw["candidates"]
    accepted = quality["used_stars"]
    sources = truth["stars"]
    associations = {i: sources[j] for i, j, _ in metrics.match_greedy(
        [(s["x"], s["y"]) for s in accepted], [(s["x"], s["y"]) for s in sources],
        [metrics.truth_match_radius(s) for s in sources])}
    assert len(accepted) == quality["star_count_used"]
    stars = []
    if accepted:
        image, masks = bridge.load_case(manifest, case)
        forbidden = ~np.isfinite(image)
        for mask in masks.values():
            forbidden |= mask != 0
        invalid_noise = stem.with_suffix(".invalid.u8")
        if invalid_noise.exists():
            forbidden |= np.fromfile(invalid_noise, dtype=np.uint8).reshape(image.shape) != 0
        level = np.fromfile(stem.with_suffix(".back.f32"), dtype="<f4").reshape(image.shape)
        noise = np.fromfile(stem.with_suffix(".rms.f32"), dtype="<f4").reshape(image.shape)
        for index, star in enumerate(accepted):
            candidate = min(catalog, key=lambda c: math.hypot(c["x"] - star["x"], c["y"] - star["y"]))
            assert math.hypot(candidate["x"] - star["x"], candidate["y"] - star["y"]) < .01
            crop = star_crop(candidate, case["width"], case["height"])
            assert not forbidden[crop].any(), (case["id"], index)
            crop_image, crop_level, crop_noise = image[crop], level[crop], noise[crop]
            aperture = aperture_shapes.paired_hfr(crop_image, crop_level, crop_noise)
            assert abs(aperture["whole"]["hfr_px"] - star["hfr_px"]) < CROP_TOL, (case["id"], index)
            fitted = None if profile_fit is None else profile_fit(crop_image, crop_level, crop_noise)
            match = associations.get(index)
            stars.append(dict(x=star["x"], y=star["y"], whole_px=star["hfr_px"],
                              crop_hw=list(crop_image.shape), fractional=aperture["fractional"], profile=fitted,
                              truth_id=None if match is None else match["id"],
                              truth_px=None if match is None else match["hfr_true_px"],
                              analytic_truth_px=None if match is None else match["hfr_analytic_px"]))
    methods = BASE_ARMS if profile_fit is None else (*BASE_ARMS, *PROFILE_ARMS)
    arms = {method: measured_arm(stars, method, sources) for method in methods}
    whole_median = arms["whole"]["hfr_px"]
    if whole_median is None:
        assert quality["hfr_px"] is None
    else:
        assert quality["status"] == "Valid" and abs(whole_median - quality["hfr_px"]) < CROP_TOL
        # Preserve the production float32 median as the classical reference.
        arms["whole"]["hfr_px"] = quality["hfr_px"]
    return dict(id=case["id"], field=truth["field"], sequence=truth["sequence"], position=truth["position"],
                p0_true=truth["p0_true"], gate_status=quality["status"], gate_rejections=quality["star_rejections"],
                background_level_status=raw["background"]["level_status"],
                background_noise_status=raw["background"]["noise_status"],
                background_config_sha256=raw["background"]["config_sha256"],
                gates_config_sha256=quality["star_gates_config_sha256"],
                detected=quality["star_count_detected"], truth_stars=len(sources),
                accepted=len(accepted), matched=len(associations), arms=arms, stars=stars)


def measure(output, apertures_only=False):
    if apertures_only:
        profile_fit = None
        profile_hash = None
    else:
        from . import integrated_profile
        profile_fit = integrated_profile.fit_profile
        profile_hash = sha(Path(integrated_profile.__file__))
    manifest = output / "manifest.json"
    truth_path = output / "truth.json"
    truth = load(truth_path)
    cases = bridge.read_manifest(manifest)["cases"]
    assert {case["id"] for case in cases} == truth.keys()
    frames = [measure_frame(output, manifest, case, truth[case["id"]], profile_fit) for case in cases]
    name = "apertures.json" if apertures_only else "measurements.json"
    dump(output / name, dict(manifest_sha256=sha(manifest), truth_sha256=sha(truth_path),
                             profile_sha256=profile_hash, aperture_sha256=sha(Path(aperture_shapes.__file__)),
                             frames=frames))
    print(f"Measured {sum(row['accepted'] for row in frames)} accepted stars across {len(frames)} frames", flush=True)


def focus_requests(frames, *, step=STEP):
    by_field = defaultdict(list)
    for frame in frames:
        by_field[frame["field"]].append(frame)
    metadata, requests = {}, []
    for field, field_frames in by_field.items():
        sequences = sorted({f["sequence"] for f in field_frames})
        for sequence in (None, *sequences):
            trial = "pooled" if sequence is None else f"sequence_{sequence}"
            group = field_frames if sequence is None else [f for f in field_frames if f["sequence"] == sequence]
            for method in group[0]["arms"]:
                identifier = f"{field}:{method}:{trial}"
                samples = [dict(position=f["position"], hfr=f["arms"][method]["hfr_px"],
                                star_count=f["arms"][method]["star_count"])
                           for f in group if clean_hfr(f["arms"][method]["hfr_px"])]
                p0 = group[0]["p0_true"]
                metadata[identifier] = dict(id=identifier, field=field, method=method, trial=trial, p0_true=p0,
                                            n_expected_frames=len(group), n_valid_frames=len(samples),
                                            n_valid_positions=len({s["position"] for s in samples}),
                                            missing_frames=[f["id"] for f in group
                                                            if not clean_hfr(f["arms"][method]["hfr_px"])],
                                            fallback_stars=sum(f["arms"][method]["fallback_stars"] for f in group))
                requests.append(dict(id=identifier, start_position=START, step_size=step, samples=samples))
    return requests, metadata


def fit_outcome(meta, response):
    converged = response["status"] == "converged"
    if not converged and response["status"] != "failed":
        raise ValueError(f"Unexpected fit status {response['status']!r}")
    p0, best = meta["p0_true"], response["best_position"]
    if converged and best is None:
        raise ValueError("FocusAgent convergence requires a best position")
    output = dict(meta, status=response["status"], best_position=best,
                  best_hfr=response["best_hfr"], fit=response["fit"], reason=response["reason"])
    output["classification"] = ("false_starless_fit" if p0 is None else "converged") if converged else (
        "insufficient_positions" if meta["n_valid_positions"] < 5 else "fit_rejected")
    output["signed_error_steps"] = best - p0 if converged and p0 is not None else None
    return output


def error_summary(values):
    absolute = [abs(value) for value in values]
    return dict(n=len(values), median_signed=median(values), median_abs=median(absolute),
                p90_abs=None if not absolute else float(np.quantile(absolute, .9)),
                max_abs=max(absolute, default=None))


def fit_summary(rows, step=STEP):
    truth_rows = [row for row in rows if row["p0_true"] is not None]
    errors = [r["signed_error_steps"] for r in truth_rows if r["signed_error_steps"] is not None]
    return dict(n_runs=len(rows), n_with_truth=len(truth_rows),
                outcomes=dict(Counter(row["classification"] for row in rows)),
                position_error_steps=error_summary(errors),
                focus_within_quarter_step=sum(abs(error) <= step / 4 for error in errors),
                focus_within_half_step=sum(abs(error) <= step / 2 for error in errors))


def measurement_summary(frames, method):
    errors, optical_errors = [], []
    refusals = Counter()
    if method != "truth":
        for frame in frames:
            for star in frame["stars"]:
                width, reason = star_width(star, method)
                if reason is not None or not clean_hfr(width):
                    refusals[reason or "invalid_width"] += 1
                    if method != "integrated_classical_fallback":
                        continue
                    width = star["whole_px"]
                if clean_hfr(star["truth_px"]):
                    errors.append(width / star["truth_px"] - 1)
                if clean_hfr(star["analytic_truth_px"]):
                    optical_errors.append(width / star["analytic_truth_px"] - 1)
    return dict(n_frames=len(frames), n_frames_with_width=sum(clean_hfr(f["arms"][method]["hfr_px"]) for f in frames),
                widths=sum(f["arms"][method]["star_count"] for f in frames),
                fallback_stars=sum(f["arms"][method]["fallback_stars"] for f in frames),
                refusals=dict(refusals), relative_pixel_truth_error=error_summary(errors),
                relative_optical_truth_error=error_summary(optical_errors))


def compare_paired(pooled, method, base_method="whole"):
    classical = {r["field"]: r for r in pooled if r["method"] == base_method and r["p0_true"] is not None}
    other = {r["field"]: r for r in pooled if r["method"] == method and r["p0_true"] is not None}
    both = [name for name, base in classical.items() if base["status"] == other[name]["status"] == "converged"]
    abs_changes = {name: abs(other[name]["signed_error_steps"]) - abs(classical[name]["signed_error_steps"])
                   for name in both}
    return dict(n_both=len(both), abs_error_change_by_field=abs_changes,
                improvements=sum(change < 0 for change in abs_changes.values()),
                regressions=sum(change > 0 for change in abs_changes.values()),
                gains=[name for name, base in classical.items()
                       if base["status"] == "failed" and other[name]["status"] == "converged"],
                losses=[name for name, base in classical.items()
                        if base["status"] == "converged" and other[name]["status"] == "failed"])


def summarize(frames, outcomes, *, step=STEP):
    pooled = [row for row in outcomes if row["trial"] == "pooled"]
    fields = {}
    methods = frames[0]["arms"].keys()
    for field in sorted({row["field"] for row in frames}):
        group = [row for row in frames if row["field"] == field]
        fields[field] = dict(frames=len(group), gate_statuses=dict(Counter(f["gate_status"] for f in group)),
                             gate_rejections=dict(sum((Counter(f["gate_rejections"]) for f in group), Counter())),
                             stars_injected=sum(f["truth_stars"] for f in group),
                             accepted=sum(f["accepted"] for f in group), matched=sum(f["matched"] for f in group),
                             methods={})
        for method in methods:
            fit = next(row for row in pooled if row["field"] == field and row["method"] == method)
            repeats = [row for row in outcomes if row["field"] == field and row["method"] == method
                       and row["trial"] != "pooled"]
            best = [r["best_position"] for r in repeats if r["best_position"] is not None]
            repeat_median = median(best)
            fields[field]["methods"][method] = dict(
                pooled=fit, repeats=repeats, repeat_converged=len(best),
                repeat_best_span_steps=None if len(best) < 2 else max(best) - min(best),
                repeat_median_abs_deviation_steps=(None if len(best) < 2 else
                                                   median([abs(x - repeat_median) for x in best])),
                measurement=measurement_summary(group, method))
    support_comparison = (compare_paired(pooled, "integrated_blind", SUPPORT_ARM)
                          if SUPPORT_ARM in methods else None)
    return dict(fields=fields, integrated_versus_support_matched_whole=support_comparison,
                methods={method: dict(
        fit=fit_summary([row for row in pooled if row["method"] == method], step),
        repeat_fit=fit_summary([row for row in outcomes if row["method"] == method and row["trial"] != "pooled"], step),
        measurements=measurement_summary(frames, method),
        versus_whole=compare_paired(pooled, method)) for method in methods})


def fit(output, binary, apertures_only=False):
    binary = binary.resolve(strict=True)
    measurements = output / ("apertures.json" if apertures_only else "measurements.json")
    design = load(output / "design.json")
    step = design["step_size"]
    grid = list(position_grid(step))
    if design["positions"] != grid or design["start_position"] != START:
        raise ValueError("Inconsistent sweep grid")
    record = load(measurements)
    if (record["manifest_sha256"] != sha(output / "manifest.json")
            or record["truth_sha256"] != sha(output / "truth.json")):
        raise ValueError("Sweep inputs changed after measurement")
    frames = record["frames"]
    expected = Counter((f["name"], pos, i) for f in design["fields"]
                       for pos in grid for i in range(EXPOSURES))
    if Counter((f["field"], f["position"], f["sequence"]) for f in frames) != expected:
        raise ValueError("Missing or duplicate exposure in synthetic sweep")
    for frame in frames:
        if "integrated_blind" in frame["arms"]:
            supported = measured_arm(frame["stars"], SUPPORT_ARM, [])
            assert supported["star_count"] == frame["arms"]["integrated_blind"]["star_count"]
            frame["arms"][SUPPORT_ARM] = supported
    stem = "focus-apertures" if apertures_only else "focus"
    requests, metadata = focus_requests(frames, step=step)
    manifest = (output / f"{stem}-requests.json").resolve()
    response = (output / f"{stem}-responses.json").resolve()
    if response.exists():
        raise FileExistsError(f"A fit receipt already exists at {response}")
    dump(manifest, requests)
    env = dict(os.environ, ACHERNAR_FOCUS_EVAL_MANIFEST=str(manifest), ACHERNAR_FOCUS_EVAL_OUT=str(response))
    command = [str(binary), "focus_eval_bridge", "--ignored", "--nocapture", "--test-threads=1"]
    proc = subprocess.run(command, env=env, capture_output=True, text=True, timeout=120)
    (output / f"{stem}.log").write_text(f"{proc.stdout}\n{proc.stderr}")
    proc.check_returncode()
    responses = load(response)
    if [req["id"] for req in requests] != [res["id"] for res in responses]:
        raise ValueError("Fit bridge returned different request IDs or order")
    config = responses[0]["config"]
    for request, reply in zip(requests, responses):
        if sorted(reply["positions"]) != grid or reply["samples"] != len(request["samples"]):
            raise ValueError(f"Fit bridge changed the position grid or sample count for {request['id']}")
        if reply["config"] != config:
            raise ValueError("Fit bridge used inconsistent focus settings")
    outcomes = [fit_outcome(metadata[res["id"]], res) for res in responses]
    result = dict(summary=summarize(frames, outcomes, step=step),
                  fit_bridge_sha256=sha(binary), fit_config=config,
                  measurements_sha256=sha(measurements), fit_requests_sha256=sha(manifest),
                  fit_responses_sha256=sha(response))
    dump(output / f"{stem}-summary.json", result)
    for method, report in result["summary"]["methods"].items():
        print(f"{method:29} {report['fit']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Generate development frames and run Rust BGE and focus gates")
    prep.add_argument("output", type=Path)
    prep.add_argument("--bge-bridge", type=Path, required=True)
    prep.add_argument("--step-size", type=int, choices=(25, 50), default=STEP)
    prep.add_argument("--seed", type=int, default=SEED, help="Positive 32-bit synthetic seed")
    meas = commands.add_parser("measure", help="Measure HFR arms on the same Rust-accepted crops")
    meas.add_argument("output", type=Path)
    meas.add_argument("--apertures-only", action="store_true")
    fits = commands.add_parser("fit", help="Run FocusAgent sweep fitting and summarize receipt")
    fits.add_argument("output", type=Path)
    fits.add_argument("--focus-bridge", type=Path, required=True)
    fits.add_argument("--apertures-only", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        if not 0 < args.seed < 2**32:
            parser.error("--seed must be a positive 32-bit integer")
        prepare(args.output, args.bge_bridge, args.seed, step=args.step_size)
    elif args.command == "measure":
        measure(args.output, args.apertures_only)
    else:
        fit(args.output, args.focus_bridge, args.apertures_only)


if __name__ == "__main__":
    main()
