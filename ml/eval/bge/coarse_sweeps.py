"""Paired development benchmark for single and staged Rust focus sweeps."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import tempfile

import numpy as np

from . import aperture_shapes, bridge, profile_sweeps as profiles, scenarios


START_OFFSETS = (0, -100, 100, -200, 200, -300, 300)
SEEDS = (1726431003, 1726431019, 1726431049)
REPLICATION_SEEDS = (1726431101, 1726431127, 1726431163)
EXPOSURES = 3
STAGES = {"coarse": 0, "recovery": 1, "fine": 2}
ARM_NAMES = ("single_50", "single_25", "coarse_fine", "coarse_recovery_fine")
FAMILIES = {f.name: f for f in profiles.FIELDS}
CROP_TOL = 2e-4
BGE_METHOD = profiles.METHOD


def grid(center, step):
    return [center + k * step for k in range(-3, 4)]


def case_layout(field, seed):
    field_seed = list(FAMILIES).index(field.name)
    rng = np.random.default_rng(np.random.SeedSequence([seed, field_seed, 0]))
    centers = np.array(profiles.CENTERS) + rng.uniform(-.49, .49, (len(profiles.CENTERS), 2))
    fluxes = rng.uniform(*field.flux_adu, len(centers))
    angle = float(rng.uniform(.17, 1.35))
    return field_seed, centers, fluxes, angle


def frame_key(field, seed, stage, position, exposure):
    return f"{field}_s{seed}_{stage}_p{position}_e{exposure}"


def render_frame(field, seed, stage, position, exposure, *, response_power=2., variable=False):
    """Independent photon/read draws by absolute motor position and acquisition stage."""
    field_seed, centers, fluxes, angle = case_layout(field, seed)
    noise_seed = [seed, field_seed, 1, STAGES[stage], position, exposure]
    rng = np.random.default_rng(np.random.SeedSequence(noise_seed))
    seeing = float(np.exp(rng.normal(0., .035)))
    if variable:
        # Shared atmospheric conditions across repeats, without perturbing
        # the per-exposure generator or using the best-focus position.
        site = np.random.default_rng([seed, field_seed, 2, STAGES[stage], position])
        seeing *= float(np.exp(site.normal(0., .07)))
        fluxes = fluxes * site.uniform(.60, 1.)
    tracking = rng.uniform(-.46, .46, 2)
    yy, xx = np.indices((profiles.HEIGHT, profiles.WIDTH))
    x, y = xx - profiles.WIDTH / 2, yy - profiles.HEIGHT / 2
    sky = 152. + .13*x - .09*y - .0011*(x*x + .8*y*y)
    if field.ridge:
        sky += 250. * np.exp(-((x - .26*y - 4.) / 5.1)**2)
        sky += 185. * np.exp(-((y + .44*x + 6.) / 6.4)**2)
    source = np.zeros_like(sky)
    if field.family != "starless":
        model = profiles.profile_parameters(field, position, seeing, angle, response_power=response_power)
        for (cx, cy), flux in zip(centers + tracking, fluxes):
            stamp = profiles.render_source(model, float(cx), float(cy), float(flux))
            scenarios._paste(source, stamp)
    photons = profiles.GAIN * (sky + source)
    analog = (rng.poisson(photons) + rng.normal(0., profiles.READ_NOISE, sky.shape)) / profiles.GAIN
    image = np.rint(profiles.PEDESTAL + analog)
    masks = {}
    if field.masks:
        bad = (xx == 148) | ((yy == 77) & (xx >= 26) & (xx <= 169))
        image[bad] = 62000.
        masks["bad_pixel"] = bad
    key = frame_key(field.name, seed, stage, position, exposure)
    metadata = dict(split="dev", seed=seed, generator_version="coarse-sweeps-v1", saturation_adu=16000.)
    return scenarios._finish(key, field.name, image, None, None, None, None, [], metadata, masks=masks)


def protocol(fit_binary, bge_binary, fractional, seeds=SEEDS):
    return dict(
        synthetic_only=True, development_split="dev", nominal_start=profiles.START,
        starts_relative_nominal=list(START_OFFSETS), actual_truth_defocus_origin="nominal start + locked field offset",
        seeds=list(seeds), exposures_per_position=EXPOSURES,
        size=[profiles.WIDTH, profiles.HEIGHT], fields=[asdict(field) for field in FAMILIES.values()],
        methods=["whole", "fractional"] if fractional else ["whole"], primary="whole",
        stage_streams=STAGES, bge_method=BGE_METHOD,
        fit_binary_sha256=profiles.sha(fit_binary), bge_binary_sha256=profiles.sha(bge_binary),
        numpy_version=np.__version__, frame_gen_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        generator="pixel-integrated profile_sweeps models; Gaussian seeing jitter, subpixel shifts, Poisson photons, read noise",
        grids=dict(single_50="7 ascending at 50 steps", single_25="7 ascending at 25 steps",
                   coarse_fine="base 50-step grid then a new 25-step grid around a measured bracket",
                   coarse_recovery_fine="if coarse has no safe bracket, at most one new 50-step grid centered ±250 along repeated directional evidence"),
        guards=dict(coarse="production fit or five distinct valid positions and repeated observations bracketing a strict interior minimum",
                    recovery="repeat-supported directional evidence, max one new grid; no truth-based direction",
                    fine="production gates; fitted best within 50 steps of center and 25 of observed minimum, with raised flanks; reject contradicted fits; no coarse fallback"),
        pairing="Initial 50- and 25-step schedules share initial-stage draws at identical absolute positions. "
                "Recovery and fine use stage-specific independent draws, including overlapping positions.",
        capture_and_travel="Every requested frame counts, including those without widths. Travel includes initial approach, "
                           "sampled grids, transition waypoints and final accepted focus or return to start on failure.",
        scores=dict(within_steps=[12.5, 25, 50], false_starless="any accepted fit on a starless scene",
                    wrong_stellar="accepted stellar fit more than 25 steps from known optical origin"))


def read_json(path):
    return json.loads(path.read_text())


def observed_widths(raw, root, manifest, case, fractional):
    quality = raw["quality"]
    whole = quality["hfr_px"]
    count = quality["star_count_used"]
    assert profiles.clean_hfr(whole) == (count > 0)
    out = {"whole": dict(hfr=whole, star_count=count)}
    if not fractional:
        return out
    if not count:
        return dict(out, fractional=dict(hfr=None, star_count=0))
    image, masks = bridge.load_case(manifest, case)
    rejected = ~np.isfinite(image)
    for mask in masks.values():
        rejected |= mask != 0
    stem = root / f"{case['id']}__{BGE_METHOD}"
    invalid = stem.with_suffix(".invalid.u8")
    if invalid.exists():
        rejected |= np.fromfile(invalid, dtype=np.uint8).reshape(image.shape) != 0
    level = np.fromfile(stem.with_suffix(".back.f32"), dtype="<f4").reshape(image.shape)
    noise = np.fromfile(stem.with_suffix(".rms.f32"), dtype="<f4").reshape(image.shape)
    widths = []
    counts = Counter()
    for star in quality["used_stars"]:
        candidate = min(raw["candidates"], key=lambda c: math.hypot(c["x"] - star["x"], c["y"] - star["y"]))
        assert math.hypot(candidate["x"] - star["x"], candidate["y"] - star["y"]) < .01
        crop = profiles.star_crop(candidate, case["width"], case["height"])
        assert not rejected[crop].any()
        pair = aperture_shapes.paired_hfr(image[crop], level[crop], noise[crop])
        assert abs(pair["whole"]["hfr_px"] - star["hfr_px"]) <= CROP_TOL
        width = pair["fractional"]["hfr_px"]
        if profiles.clean_hfr(width) and pair["fractional"]["reason"] is None:
            widths.append(width)
        else:
            counts[pair["fractional"]["reason"] or "invalid_width"] += 1
    out["fractional"] = dict(hfr=profiles.median(widths), star_count=len(widths), refusals=dict(counts))
    return out


class FrameCache:
    """Store verified measurement receipts while keeping only one transient image batch."""

    def __init__(self, root, binary, fractional, *, renderer=render_frame):
        self.renderer = renderer
        self.root = root
        self.binary = binary
        self.fractional = fractional
        self.path = root / "frame-cache.jsonl"
        self.stats = root / "detection-batches.jsonl"
        self.rows = {}
        if self.path.exists():
            with self.path.open() as stream:
                for line in stream:
                    row = json.loads(line)
                    key = frame_key(row["field"], row["seed"], row["stage"], row["position"], row["exposure"])
                    if row["frame_id"] != key or key in self.rows:
                        raise ValueError("Duplicate or inconsistent focus exposure")
                    self.rows[key] = row

    def measure(self, field, seed, stage, positions, method):
        keys = [(p, e, frame_key(field, seed, stage, p, e)) for p in positions for e in range(EXPOSURES)]
        missing = [(p, e, key) for p, e, key in keys if key not in self.rows]
        for offset in range(0, len(missing), 60):
            self._fill(field, seed, stage, missing[offset:offset+60])
        return [dict(position=p, frame_id=key, hfr=self.rows[key]["arms"][method]["hfr"],
                     star_count=self.rows[key]["arms"][method]["star_count"]) for p, _, key in keys]

    def _fill(self, field, seed, stage, requests):
        with tempfile.TemporaryDirectory(prefix="capture-", dir=self.root) as temporary:
            work = Path(temporary)
            frames = [self.renderer(FAMILIES[field], seed, stage, position, exposure)
                      for position, exposure, _ in requests]
            cases = bridge.write_inputs(frames, work)
            manifest = bridge.write_methods_manifest(cases, work, [BGE_METHOD], write_maps=self.fractional)
            target = work / "outputs"
            receipt = bridge.run_binary_timed(str(self.binary), manifest.resolve(), target.resolve(),
                                              work / "detect.log", timeout_s=120)
            if receipt["returncode"] != 0:
                log = (work / "detect.log").read_text()
                (self.root / "detect-failure.log").write_text(log)
                raise RuntimeError("Rust detector failed. See detect-failure.log")
            appended = []
            for case, frame, (position, exposure, key) in zip(cases, frames, requests):
                assert case["id"] == key
                raw = read_json(target / f"{key}__{BGE_METHOD}.json")
                if raw.get("error"):
                    raise RuntimeError(f"{key}: {raw['error']}")
                appended.append(dict(
                    frame_id=key, field=field, seed=seed, stage=stage, position=position, exposure=exposure,
                    hashes=frame.input_hashes(), gate_status=raw["quality"]["status"],
                    gate_rejections=raw["quality"]["star_rejections"], detected=raw["quality"]["star_count_detected"],
                    background_config=raw["background"]["config_sha256"],
                    gate_config=raw["quality"]["star_gates_config_sha256"],
                    arms=observed_widths(raw, target, manifest, case, self.fractional)))
            with self.path.open("a") as stream:
                for row in appended:
                    print(json.dumps(row, sort_keys=True, allow_nan=False), file=stream)
                    self.rows[row["frame_id"]] = row
            with self.stats.open("a") as stream:
                print(json.dumps(dict(field=field, seed=seed, stage=stage, frames=len(appended),
                                      wall_s=receipt["wall_s"], peak_rss_bytes=receipt["peak_rss_bytes"])), file=stream)


def prepare_cache(cache, seeds):
    initial = sorted({position for offset in START_OFFSETS for step in (25, 50)
                      for position in grid(profiles.START + offset, step)})
    for seed in seeds:
        for field in FAMILIES:
            cache.measure(field, seed, "coarse", initial, "whole")
            print(f"Initial frames {field} seed {seed}: {len(initial) * EXPOSURES}", flush=True)


def prepare(output, fit_binary, bge_binary, fractional, *, replication=False):
    output.mkdir(parents=True, exist_ok=True)
    seeds = REPLICATION_SEEDS if replication else SEEDS
    planned = json.loads(json.dumps(protocol(fit_binary, bge_binary, fractional, seeds)))
    path = output / "protocol.json"
    if path.exists():
        frozen = read_json(path)
        if frozen != planned:
            raise ValueError("Protocol differs from existing frozen design")
    else:
        if (output / "frame-cache.jsonl").exists():
            raise ValueError("Cannot adopt cached exposures without a protocol")
        profiles.dump(path, planned)
        (output / "generator-source.py").write_bytes(Path(__file__).read_bytes())
    prepare_cache(FrameCache(output, bge_binary, fractional), seeds)


def legitimate_samples(frames):
    return [dict(position=f["position"], hfr=f["hfr"], star_count=f["star_count"])
            for f in frames if profiles.clean_hfr(f["hfr"])]


def single_result(reply, start, frames):
    """Account for the same acquisition path and failure return as staged runs."""
    best = reply["best_position"]
    path = [start, *reply["positions"]]
    destination = start if best is None else best
    if destination != path[-1]:
        path.append(destination)
    return dict(status=reply["status"], reason=reply["reason"], best_position=best,
                path=path, travel=sum(abs(a - b) for a, b in zip(path, path[1:])),
                requests=[dict(stage="single", positions=reply["positions"], frames=frames,
                               center=start, step_size=reply["config"]["initial_step_size"])],
                coarse=reply, recovery=None, fine=None, decision=None)


def grade(result, p0):
    best = result["best_position"]
    error = None if p0 is None or best is None else best - p0
    if result["status"] == "failed":
        assert best is None
        classification = "failed"
    else:
        assert result["status"] == "converged" and best is not None
        classification = "false_starless" if p0 is None else "wrong_stellar" if abs(error) > 25 else "accurate"
    observed_travel = sum(abs(a - b) for a, b in zip(result["path"], result["path"][1:]))
    assert observed_travel == result["travel"]
    if best is None:
        assert result["path"][0] == result["path"][-1]
    stages = []
    for stage in result["requests"]:
        samples = legitimate_samples(stage["frames"])
        assert len(stage["frames"]) == len(stage["positions"]) * EXPOSURES
        stages.append(dict(stage=stage["stage"], step_size=stage["step_size"], positions=stage["positions"],
                           center=stage["center"], n_valid_frames=len(samples),
                           n_valid_positions=len({s["position"] for s in samples}),
                           frame_ids=[s["frame_id"] for s in stage["frames"]]))
    return dict(status=result["status"], classification=classification, reason=result["reason"],
                best_position=best, error_steps=error, travel=result["travel"], path=result["path"],
                frame_count=sum(len(stage["frame_ids"]) for stage in stages), requests=stages,
                decision=result["decision"], fits={name: result[name] for name in ("coarse", "recovery", "fine")})


def fit_baselines(binary, folder, scenarios_, cache, method, validate):
    requests, captured = [], {}
    for ident, field, seed, offset in scenarios_:
        start = profiles.START + offset
        frames = cache.measure(field, seed, "coarse", grid(start, 25), method)
        captured[ident] = frames
        requests.append(dict(id=ident, start_position=start, step_size=25, samples=legitimate_samples(frames)))
    manifest = (folder / "direct-25-requests.json").resolve()
    response = (folder / "direct-25-responses.json").resolve()
    profiles.dump(manifest, requests)
    env = dict(os.environ, ACHERNAR_FOCUS_EVAL_MANIFEST=str(manifest), ACHERNAR_FOCUS_EVAL_OUT=str(response))
    command = [str(binary), "focus_eval_bridge", "--ignored", "--nocapture", "--test-threads=1"]
    with (folder / "direct-25.log").open("w") as log:
        subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=120)
    replies = read_json(response)
    if len(replies) != len(requests):
        raise ValueError("Missing direct-25 fit receipts")
    for request, reply in zip(requests, replies):
        validate(request, reply)
    return {reply["id"]: single_result(reply, reply["positions"][3], captured[reply["id"]]) for reply in replies}


def cost_summary(rows):
    travel = [x["travel"] for x in rows]
    frames = [x["frame_count"] for x in rows]
    return dict(travel_total=sum(travel), travel_mean=statistics.mean(travel), travel_median=statistics.median(travel),
                travel_max=max(travel), frames_total=sum(frames), frames_mean=statistics.mean(frames),
                frames_median=statistics.median(frames), frames_max=max(frames))


def stage_stats(trials, arm):
    groups = defaultdict(list)
    for trial in trials:
        result = trial["arms"][arm]
        path = result["path"]
        current = 0
        for stage in result["requests"]:
            points = stage["positions"]
            first = next(i for i in range(current + 1, len(path)) if path[i:i+len(points)] == points)
            route = path[current:first+len(points)]
            movement = sum(abs(a - b) for a, b in zip(route, route[1:]))
            current = first + len(points) - 1
            name = stage["stage"]
            fit = result["fits"]["coarse" if name == "single" else name]
            best, p0 = fit["best_position"], trial["p0_true"]
            groups[name].append(dict(frames=len(stage["frame_ids"]), travel=movement,
                                     converged=fit["status"] == "converged", false_fit=p0 is None and best is not None,
                                     error=None if p0 is None or best is None else best - p0))
        remaining = path[current:]
        groups["final_transfer"].append(dict(frames=0, travel=sum(abs(a - b) for a, b in zip(remaining, remaining[1:])),
                                             converged=False, false_fit=False, error=None))
    return {name: dict(entries=len(rows), frames=sum(r["frames"] for r in rows), travel=sum(r["travel"] for r in rows),
                       intermediate_fits=sum(r["converged"] for r in rows), false_starless=sum(r["false_fit"] for r in rows),
                       intermediate_position_error_steps=profiles.error_summary([r["error"] for r in rows if r["error"] is not None]))
            for name, rows in groups.items()}


def arm_stats(trials, arm):
    rows = [t["arms"][arm] for t in trials]
    errors = [x["error_steps"] for x in rows if x["error_steps"] is not None]
    costs = dict(all=cost_summary(rows))
    for label in ("converged", "failed"):
        eligible = [x for x in rows if x["status"] == label]
        costs[label] = cost_summary(eligible) if eligible else None
    failures = Counter(x["reason"] for x in rows if x["status"] == "failed")
    return dict(n=len(trials), n_stellar=sum(t["p0_true"] is not None for t in trials),
                counts=dict(Counter(x["classification"] for x in rows)),
                position_error_steps=profiles.error_summary(errors),
                within_12p5=sum(abs(e) <= 12.5 for e in errors), within_25=sum(abs(e) <= 25 for e in errors),
                within_50=sum(abs(e) <= 50 for e in errors),
                stage_entries=dict(Counter(s["stage"] for x in rows for s in x["requests"])),
                decisions=dict(Counter(x["decision"] for x in rows if x["decision"])),
                fit_failures=dict(failures), stages=stage_stats(trials, arm), costs=costs)


def paired_stats(trials, candidate, baseline):
    statuses, shared = Counter(), []
    for row in trials:
        x, y = row["arms"][baseline], row["arms"][candidate]
        statuses[f"{x['classification']}->{y['classification']}"] += 1
        if x["error_steps"] is not None and y["error_steps"] is not None:
            shared.append(abs(y["error_steps"]) - abs(x["error_steps"]))
    return dict(transitions=dict(statuses), shared=len(shared), better=sum(v < 0 for v in shared),
                tied=sum(v == 0 for v in shared), worse=sum(v > 0 for v in shared),
                median_paired_abs_error_change=profiles.median(shared))


def summarize_trials(trials):
    def group(rows):
        result = {arm: arm_stats(rows, arm) for arm in ARM_NAMES}
        result["paired_vs_50"] = {arm: paired_stats(rows, arm, "single_50") for arm in ARM_NAMES[1:]}
        result["paired_recovery_vs_two_pass"] = paired_stats(rows, "coarse_recovery_fine", "coarse_fine")
        return result
    return dict(all=group(trials), by_offset={offset: group([r for r in trials if r["offset"] == offset])
                                             for offset in START_OFFSETS},
                by_field={field: group([r for r in trials if r["field"] == field]) for field in FAMILIES},
                by_abs_offset={str(size): group([r for r in trials if abs(r["offset"]) == size])
                               for size in sorted({abs(o) for o in START_OFFSETS})})


def evaluate(output, fit_binary, bge_binary, method, policy_source=None, sparse_recovery=False):
    if policy_source is None:
        from . import coarse_focus
    else:
        spec = importlib.util.spec_from_file_location("archived_coarse_policy", policy_source)
        coarse_focus = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(coarse_focus)
    lock = read_json(output / "protocol.json")
    seeds = tuple(lock["seeds"])
    planned = protocol(fit_binary, bge_binary, "fractional" in lock["methods"], seeds)
    if (seeds not in (SEEDS, REPLICATION_SEEDS) or method not in lock["methods"]
            or lock != json.loads(json.dumps(planned))):
        raise ValueError("Evaluation differs from the frozen protocol")
    folder = output / (f"{method}-sparse" if sparse_recovery else method)
    folder.mkdir()
    policy = Path(coarse_focus.__file__)
    policy_hash = profiles.sha(policy)
    profiles.dump(folder / "policy-lock.json", dict(policy_sha256=policy_hash,
                  protocol_sha256=profiles.sha(output / "protocol.json"), method=method,
                  sparse_recovery=sparse_recovery))
    cache = FrameCache(output, bge_binary, "fractional" in lock["methods"])
    cases = [(f"case_{index:03d}", field, seed, offset) for index, (field, seed, offset) in enumerate(
        (f, s, o) for s in seeds for f in FAMILIES for o in START_OFFSETS)]
    direct = fit_baselines(fit_binary, folder, cases, cache, method, coarse_focus._validate_reply)
    rust_fit = coarse_focus.RustBridge(fit_binary, folder / "rust-staged")
    trials = []
    with (folder / "sweeps.jsonl").open("w") as stream:
        for ident, field, seed, offset in cases:
            start = profiles.START + offset

            def measure(stage, positions):
                return cache.measure(field, seed, stage, positions, method)

            basic = coarse_focus.run_search(start, measure, rust_fit, f"{ident}:basic", exposures=EXPOSURES)
            first = single_result(basic["coarse"], start, basic["requests"][0]["frames"])
            # Reuse the byte-identical measured initial sweep and classical fit
            # for the recovery arm. Subsequent Rust requests use their own IDs.
            def recovery_fit(request):
                if request["id"].endswith(":coarse"):
                    return dict(basic["coarse"], id=request["id"])
                return rust_fit(request)

            recovery_options = {"sparse_recovery": True} if sparse_recovery else {}
            recovery = coarse_focus.run_search(start, measure, recovery_fit, f"{ident}:recovery",
                                                exposures=EXPOSURES, recover=True, **recovery_options)
            if basic["requests"][0]["frames"] != recovery["requests"][0]["frames"]:
                raise ValueError("Initial exposures differ between the staged arms")
            # Truth is used only once all four measurement policies have returned.
            offset_true = FAMILIES[field].offset
            p0 = None if offset_true is None else profiles.START + offset_true
            runs = dict(single_50=first, single_25=direct[ident], coarse_fine=basic, coarse_recovery_fine=recovery)
            row = dict(id=ident, field=field, seed=seed, p0_true=p0, offset=offset, start_position=start,
                       actual_initial_error=None if p0 is None else start - p0,
                       arms={arm: grade(result, p0) for arm, result in runs.items()})
            trials.append(row)
            print(json.dumps(row, sort_keys=True, allow_nan=False), file=stream, flush=True)
            if len(trials) % 14 == 0:
                print(f"{method} evaluated {len(trials)}/{len(cases)} paired starts", flush=True)
    assert profiles.sha(policy) == policy_hash, "Policy source changed during the evaluation"
    profiles.dump(folder / "summary.json", summarize_trials(trials))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare", help="Freeze protocol and precompute initial frames")
    q = commands.add_parser("evaluate", help="Evaluate all four paired sweep strategies")
    report = commands.add_parser("summarize", help="Summarize immutable archived trials without rerunning them")
    report.add_argument("output", type=Path)
    report.add_argument("--method", choices=("whole", "fractional"), default="whole")
    report.add_argument("--sparse-recovery", action="store_true")
    for command in (p, q):
        command.add_argument("output", type=Path)
        command.add_argument("--fit-bridge", type=Path, required=True)
        command.add_argument("--bge-bridge", type=Path, help="Defaults to the same test binary as --fit-bridge")
    p.add_argument("--whole-only", action="store_true")
    p.add_argument("--replication", action="store_true", help="Use the second development draw set")
    q.add_argument("--method", choices=("whole", "fractional"), default="whole")
    q.add_argument("--policy-source", type=Path, help="Replay an archived policy source")
    q.add_argument("--sparse-recovery", action="store_true", help="Enable sparse policy in a separate output folder")
    args = parser.parse_args()
    if args.command == "summarize":
        folder = args.output / (args.method + ("-sparse" if args.sparse_recovery else ""))
        with (folder / "sweeps.jsonl").open() as stream:
            trials = [json.loads(line) for line in stream]
        seeds = tuple(read_json(args.output / "protocol.json")["seeds"])
        expected = {(s, f, o) for s in seeds for f in FAMILIES for o in START_OFFSETS}
        if (seeds not in (SEEDS, REPLICATION_SEEDS) or len(trials) != len(expected)
                or {(t["seed"], t["field"], t["offset"]) for t in trials} != expected):
            raise ValueError("Expected the complete frozen matrix")
        print(json.dumps(summarize_trials(trials), indent=2, sort_keys=True, allow_nan=False))
        return
    fit_binary = args.fit_bridge.resolve(strict=True)
    bge_binary = (args.bge_bridge or args.fit_bridge).resolve(strict=True)
    if args.command == "prepare":
        prepare(args.output, fit_binary, bge_binary, not args.whole_only, replication=args.replication)
    else:
        evaluate(args.output, fit_binary, bge_binary, args.method, args.policy_source, args.sparse_recovery)


if __name__ == "__main__":
    main()
