"""Causal, offline autofocus benchmark with simulated motor and observing histories."""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from itertools import groupby
from pathlib import Path

import numpy as np

from . import (
    bridge,
    coarse_focus,
    recovery_static,
    recovery_width,
    relative_focus,
    scenarios,
)
from . import coarse_sweeps as scenes
from . import paired_focus as paired
from . import profile_sweeps as profiles
from . import traditional_focus as classic

FRAME_CAP, TRAVEL_CAP = 63, 2100
EXPOSURES = scenes.EXPOSURES
SMOKE_FIELDS = ("moffat_weak", "starless_masked_crossing")
SEEDS = (1726439423, 1726439437, 1726439461, 1726439487, 1726439511, 1726439529, 1726439557, 1726439583)
DEFAULT_OFFSETS = (0, -100, 100, -200, 200, -300, 300)


@dataclass(frozen=True)
class Timing:
    exposure_ms: int = 1000
    readout_ms: int = 500
    command_ms: int = 20
    settle_ms: int = 250
    steps_per_second: int = 500

    def __post_init__(self):
        if (
            self.exposure_ms <= 0
            or self.steps_per_second <= 0
            or min(self.readout_ms, self.command_ms, self.settle_ms) < 0
        ):
            raise ValueError("Invalid serial acquisition timing")


@dataclass(frozen=True)
class Condition:
    backlash_gap_steps: int = 0
    weather: bool = False
    drift: bool = False


CONDITIONS = {
    "ideal": Condition(),
    "slack": Condition(20),
    "weather": Condition(weather=True),
    "weather_slack": Condition(20, weather=True),
    "drift": Condition(drift=True),
    "drift_slack": Condition(20, drift=True),
    "weather_drift": Condition(weather=True, drift=True),
    "all": Condition(20, weather=True, drift=True),
}
SMOKE_CONDITIONS = ("ideal", "slack", "weather_drift", "all")


def directions(seed):
    """Use a balanced 2×2 assignment of initial load and thermal drift signs."""
    i = SEEDS.index(seed)
    return (1 if i % 2 == 0 else -1), (1 if i // 2 % 2 == 0 else -1)


class Environment:
    """Independent time-indexed OU seeing and transmission, plus optional drift."""

    interval_ms = 1000
    horizon_ms = 300_000
    correlation_s = 30.0
    seeing_scale = 0.07
    transmission_scale = 0.14
    drift_steps_per_second = 0.08

    def __init__(self, seed, field, condition, drift_sign):
        self.condition, self.drift_sign = condition, drift_sign
        field_index = list(scenes.FAMILIES).index(field.name)
        self.times = np.arange(0, self.horizon_ms + self.interval_ms, self.interval_ms)
        self.weather = [self._path(seed, field_index, channel) for channel in (320, 930)]

    def _path(self, seed, field, channel):
        rng = np.random.default_rng([seed, field, channel])
        innovation = rng.standard_normal(len(self.times))
        value = innovation.copy()
        rho = math.exp(-self.interval_ms / 1000 / self.correlation_s)
        for i in range(1, len(value)):
            value[i] = rho * value[i - 1] + math.sqrt(1 - rho * rho) * innovation[i]
        return value

    def at(self, ms):
        if not 0 <= ms <= self.horizon_ms:
            raise ValueError("Acquisition exceeded the declared simulation horizon")
        if not self.condition.weather:
            return 1.0, 0.8
        seeing, throughput = (np.interp(ms, self.times, values) for values in self.weather)
        return math.exp(self.seeing_scale * seeing), float(
            np.clip(0.8 * math.exp(self.transmission_scale * throughput), 0.55, 1.0)
        )

    def drift_at(self, ms):
        return self.drift_sign * self.drift_steps_per_second * ms / 1000 if self.condition.drift else 0.0


class Timeline:
    """A serial commanded path and a calibrated positive-direction play operator."""

    def __init__(self, start, timing, gap, loaded_direction):
        if loaded_direction not in (-1, 1) or gap < 0:
            raise ValueError("Invalid initial mechanical state")
        self.start = start
        self.timing = timing
        self.gap = gap
        self.initial_load = self.direction = loaded_direction
        self.initial_applied = start if loaded_direction == 1 else start + gap
        self.command = start
        self.applied = self.initial_applied
        self.path = [start]
        self.motion = []
        self.frames = []
        self.clock = Counter()
        self.physical_travel = 0
        self.reversals = 0

    def fork(self):
        copy = Timeline(self.start, self.timing, self.gap, self.initial_load)
        for name in ("direction", "command", "applied", "physical_travel", "reversals"):
            setattr(copy, name, getattr(self, name))
        for name in ("path", "motion", "frames", "clock"):
            setattr(copy, name, getattr(self, name).copy())
        return copy

    @property
    def ms(self):
        return sum(self.clock.values())

    def move(self, target):
        if not 0 <= target <= 50_000 or abs(target - self.command) > 500:
            raise ValueError("Invalid command trajectory")
        delta = target - self.command
        if not delta:
            return
        direction = 1 if delta > 0 else -1
        before = self.applied
        self.applied = min(target + self.gap, max(self.applied, target))
        self.physical_travel += abs(self.applied - before)
        self.reversals += int(direction != self.direction)
        self.direction, self.command = direction, target
        self.clock["movement"] += math.ceil(1000 * abs(delta) / self.timing.steps_per_second)
        self.clock["command"] += self.timing.command_ms
        self.clock["settle"] += self.timing.settle_ms
        self.path.append(target)
        self.motion.append(
            dict(
                commanded=target,
                applied=self.applied,
                direction=direction,
                slack=self.applied - target,
                completed_ms=self.ms,
            )
        )

    def exposure(self, stage, repeat):
        start = self.ms
        mid = start + self.timing.exposure_ms // 2
        self.clock["exposure"] += self.timing.exposure_ms
        self.clock["readout"] += self.timing.readout_ms
        return dict(
            stage=stage,
            repeat=repeat,
            exposure_start_ms=start,
            exposure_mid_ms=mid,
            readout_end_ms=self.ms,
            commanded=self.command,
            applied=self.applied,
            slack=self.applied - self.command,
            direction=self.direction,
        )


class Scene:
    """Renderer and target scorer, isolated from the search policies."""

    def __init__(self, field, seed, condition, drift_sign):
        self.field, self.seed = field, seed
        self.environment = Environment(seed, field, condition, drift_sign)
        self.index, self.centers, self.fluxes, self.angle = scenes.case_layout(field, seed)
        y, x = np.indices((profiles.HEIGHT, profiles.WIDTH))
        xx, yy = x - profiles.WIDTH / 2, y - profiles.HEIGHT / 2
        self.sky = 152.0 + 0.13 * xx - 0.09 * yy - 0.0011 * (xx * xx + 0.8 * yy * yy)
        if field.ridge:
            self.sky += 250.0 * np.exp(-(((xx - 0.26 * yy - 4.0) / 5.1) ** 2))
            self.sky += 185.0 * np.exp(-(((yy + 0.44 * xx + 6.0) / 6.4) ** 2))
        self.masks = {"bad_pixel": (x == 148) | ((y == 77) & (x >= 26) & (x <= 169))} if field.masks else {}

    def true_at(self, ms):
        if self.field.offset is None:
            return None
        return profiles.START + self.field.offset + self.environment.drift_at(ms)

    def render(self, ident, capture):
        time = capture["exposure_mid_ms"]
        seeing, throughput = self.environment.at(time)
        rng = np.random.default_rng([self.seed, self.index, 980, time])
        seeing *= math.exp(rng.normal(0.0, 0.035))
        shift = rng.uniform(-0.46, 0.46, 2)
        source = np.zeros_like(self.sky)
        if self.field.offset is not None:
            optics = replace(self.field, offset=self.field.offset + self.environment.drift_at(time))
            psf = profiles.profile_parameters(optics, capture["applied"], seeing, self.angle)
            for (x, y), flux in zip(self.centers + shift, self.fluxes, strict=True):
                scenarios._paste(source, profiles.render_source(psf, x, y, flux * throughput))
        photons = profiles.GAIN * (self.sky + source)
        values = (rng.poisson(photons) + rng.normal(0.0, profiles.READ_NOISE, photons.shape)) / profiles.GAIN
        image = np.rint(profiles.PEDESTAL + values)
        if self.masks:
            image[self.masks["bad_pixel"]] = 62000.0
        metadata = dict(
            split="dev", seed=self.seed, generator_version="trajectory-focus-1", saturation_adu=16000.0
        )
        result = scenarios._finish(
            ident, self.field.name, image, None, None, None, None, [], metadata, masks=self.masks
        )
        return result, dict(seeing=seeing, throughput=throughput, truth_at_exposure=self.true_at(time))


class Detector:
    def __init__(self, binary, folder):
        self.binary, self.folder = binary, folder
        self.widths = {}

    def originals(self, frames):
        pending = [f for f in frames if f.id not in self.widths]
        if pending:
            with tempfile.TemporaryDirectory(prefix="detector-", dir=self.folder) as name:
                work = Path(name)
                cases = bridge.write_inputs(pending, work)
                manifest = bridge.write_methods_manifest(cases, work, [scenes.BGE_METHOD], write_maps=False)
                out = work / "outputs"
                log = work / "detector.log"
                receipt = bridge.run_binary_timed(str(self.binary), manifest, out, log, timeout_s=120)
                if receipt["returncode"]:
                    raise RuntimeError(log.read_text())
                for f, case in zip(pending, cases, strict=True):
                    raw = json.loads((out / f"{f.id}__{scenes.BGE_METHOD}.json").read_text())
                    if raw.get("error"):
                        raise RuntimeError(f"Rust extraction failed for {f.id}: {raw['error']}")
                    self.widths[f.id] = scenes.observed_widths(raw, out, manifest, case, False)["whole"]
        return [self.widths[f.id] for f in frames]

    @staticmethod
    def tracked(frames):
        masks = [dict(f.masks, saturated=f.image >= f.metadata["saturation_adu"]) for f in frames]
        return recovery_width.measure_stage([f.image for f in frames], masks, registered=True)["frames"]


class BudgetExceeded(Exception):
    """The next complete stage would overrun the capture or restore reserve."""


class Acquisition:
    def __init__(self, timeline, renderer, detector, label):
        self.history = timeline
        self.render = renderer
        self.detector, self.label = detector, label
        self.cache = {}
        self.log = {}
        self.stages = []
        self.preflights = []

    def measure(self, stage, positions, *, tracked=False, retry=False, fit_widths=True, staged=False):
        history = self.history
        keys = [(stage, p, i) for p in positions for i in range(EXPOSURES)]
        if not retry and any(k in self.cache for k in keys):
            raise ValueError("Original acquisition unexpectedly reused a frame")
        new = [k for k in keys if k not in self.cache]
        targets = list(dict.fromkeys(k[1] for k in new))
        visits = (
            coarse_focus._route(history.path, targets, positions[len(positions) // 2])
            if staged and not retry
            else classic.route(history.path, targets)
        )
        restore = classic.route(visits, [history.start]) if visits is not None else None
        reserved_travel = classic.travel(restore) if restore is not None else None
        affordable = (
            restore is not None
            and len(history.frames) + len(new) <= FRAME_CAP
            and reserved_travel <= TRAVEL_CAP
        )
        self.preflights.append(
            dict(
                stage=stage,
                retry=retry,
                allowed=affordable,
                reused=len(keys) - len(new),
                new=len(new),
                prior_frames=len(history.frames),
                move_waypoints=visits[len(history.path) :] if visits is not None else None,
                restore_waypoints=restore[len(visits) :] if restore is not None else None,
                reserved_commanded_travel=reserved_travel,
            )
        )
        if not affordable:
            raise BudgetExceeded
        # Walk each scheduled station separately so a recovery waypoint that
        # is itself on the grid never causes a premature exposure.
        for target in targets:
            route = (
                coarse_focus._route(history.path, [target], positions[len(positions) // 2])
                if staged and not retry
                else classic.route(history.path, [target])
            )
            for waypoint in route[len(history.path) :]:
                history.move(waypoint)
            for key in (k for k in new if k[1] == target):
                capture = history.exposure(stage, key[2])
                ident = f"{self.label}_t{capture['exposure_mid_ms']}_p{capture['applied']}"
                frame, conditions = self.render(ident, capture)
                history.frames.append(ident)
                self.cache[key] = frame
                self.log[ident] = dict(capture, **conditions, hashes=frame.input_hashes())
        if history.path != [p for p, _ in groupby(visits)]:
            raise AssertionError("Executed station waypoints differ from preflight")
        frames = [self.cache[k] for k in keys]
        # Report only commanded positions and measured widths to the policy.
        entry = dict(
            stage=stage,
            source="tracking" if tracked else "rust",
            positions=positions,
            frame_ids=[f.id for f in frames],
        )
        self.stages.append(entry)
        if not fit_widths:
            return frames
        rows = self.width_rows(positions, frames, tracked)
        entry["widths"] = rows
        return rows

    def width_rows(self, positions, frames, tracked):
        widths = self.detector.tracked(frames) if tracked else self.detector.originals(frames)
        return [
            dict(
                frame_id=f.id,
                position=positions[i // EXPOSURES],
                hfr=float(m["hfr"]) if m["hfr"] is not None else None,
                star_count=int(m["star_count"]),
            )
            for i, (f, m) in enumerate(zip(frames, widths, strict=True))
        ]


def landed(history, best, reason, scene):
    n_scan_moves = len(history.motion)
    scan_ms, scan_command, scan_applied = history.ms, history.command, history.applied
    route = classic.route(history.path, [history.start if best is None else best])
    if classic.travel(route) > TRAVEL_CAP:
        best, reason = None, "final_travel_budget"
        route = classic.route(history.path, [history.start])
    if classic.travel(route) > TRAVEL_CAP:
        raise AssertionError("Unreserved return")
    for waypoint in route[len(history.path) :]:
        history.move(waypoint)
    p0, p_end = scene.true_at(0), scene.true_at(history.ms)
    target = history.applied if best is not None else None
    physical_error = target - p_end if p_end is not None and target is not None else None
    commanded_error = best - p_end if p_end is not None and best is not None else None
    initial_epoch_error = target - p0 if p0 is not None and target is not None else None

    def category(error):
        if best is None:
            return "declined"
        if p_end is None:
            return "false_starless"
        return "correct" if abs(error) <= 25 else "wrong"

    return dict(
        best_position=best,
        reason=reason,
        classification=category(physical_error),
        commanded_classification=category(commanded_error),
        physical_error=physical_error,
        commanded_error=commanded_error,
        initial_epoch_error=initial_epoch_error,
        p0_initial=p0,
        p0_at_terminal=p_end,
        commanded_terminal=history.command,
        applied_terminal=history.applied,
        terminal_slack=history.applied - history.command,
        initial_applied=history.initial_applied,
        initial_load=history.initial_load,
        terminal_direction=history.direction,
        physical_restore_offset=history.applied - history.initial_applied if best is None else None,
        n_scan_moves=n_scan_moves,
        scan_ms=scan_ms,
        scan_command=scan_command,
        scan_applied=scan_applied,
        frame_count=len(history.frames),
        frame_ids=list(history.frames),
        path=list(history.path),
        travel=classic.travel(history.path),
        physical_travel=history.physical_travel,
        reversals=history.reversals,
        elapsed_ms=history.ms,
        timing_ms=dict(history.clock),
        motion=list(history.motion),
    )


def wide(scene, detector, timeline, label):
    captures = Acquisition(timeline, scene.render, detector, label)
    start = timeline.start
    grid = classic.grid(start, 17, 50)
    frames = captures.measure("coarse", grid, fit_widths=False)
    original, registered = (captures.width_rows(grid, frames, tracked) for tracked in (False, True))
    observed = captures.stages[0]
    receipt = dict(
        path=timeline.path, positions=grid, frame_count=len(frames), frame_ids=observed["frame_ids"]
    )

    def standard(stream):
        fit = classic.conventional_fit(stream, "hyperbola")
        return relative_focus.landing(receipt, fit, False)

    a, b = standard(original), standard(registered)
    decisions = dict(wide_original=a, wide_retry=recovery_static.same_grid_retry(a, b))
    for name, options in (
        ("wide_symmetric", {}),
        ("wide_regularized", dict(two_sided=True, regularized=True)),
    ):
        solutions = [
            relative_focus.landing(receipt, relative_focus.refit(f, **options), False)
            for f in (original, registered)
        ]
        decisions[name] = paired.matched_grid(*solutions)
    outputs = {
        k: landed(timeline.fork(), v["best_position"], v["reason"], scene) for k, v in decisions.items()
    }
    return outputs, dict(captures=captures.log, raw_widths=original, tracked_widths=registered)


def staged(scene, detector, finder, timeline, label):
    captures = Acquisition(timeline, scene.render, detector, label)

    def attempt(retry=False):
        def measure(stage, positions):
            return captures.measure(stage, positions, tracked=retry, retry=retry, staged=True)

        try:
            result = coarse_focus.run_search(
                timeline.start,
                measure,
                finder,
                label + ("_retry" if retry else "_primary"),
                recover=True,
                sparse_recovery=True,
            )
            receipt = landed(timeline, result["best_position"], result["reason"], scene)
            if not retry and receipt["reason"] != "final_travel_budget":
                if receipt["path"] != [p for p, _ in groupby(result["path"])]:
                    raise AssertionError("Original staged route differs from the unchanged planner")
            return receipt
        except BudgetExceeded:
            return landed(timeline, None, "budget_preflight", scene)

    primary = attempt()
    retry = primary if primary["best_position"] is not None else attempt(retry=True)
    return dict(staged_original=primary, staged_retry=retry), dict(
        captures=captures.log, groups=captures.stages, preflights=captures.preflights
    )


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["condition"]].append(row)

    def arms_for(cases):
        report = {}
        for name in cases[0]["arms"]:
            results = [case["arms"][name] for case in cases]
            counts = Counter(result["classification"] for result in results)
            changed = Counter(f"{r['commanded_classification']}->{r['classification']}" for r in results)
            quantities = (
                "frame_count",
                "elapsed_ms",
                "travel",
                "physical_travel",
                "reversals",
                "terminal_slack",
            )
            costs = {}
            for key in quantities:
                values = [r[key] for r in results]
                costs[key] = dict(mean=float(np.mean(values)), maximum=max(values))
            report[name] = dict(
                n=len(results),
                stellar=sum(r["p0_initial"] is not None for r in results),
                starless=sum(r["p0_initial"] is None for r in results),
                physical=dict(counts),
                commanded=dict(Counter(r["commanded_classification"] for r in results)),
                state_transitions=dict(changed),
                within_12p5=sum(
                    r["physical_error"] is not None and abs(r["physical_error"]) <= 12.5 for r in results
                ),
                commanded_within_12p5=sum(
                    r["commanded_error"] is not None and abs(r["commanded_error"]) <= 12.5 for r in results
                ),
                refused_reasons=dict(Counter(r["reason"] for r in results if r["best_position"] is None)),
                shifted_restores=sum(r["physical_restore_offset"] not in (None, 0) for r in results),
                costs=costs,
            )
        return report

    def comparison(cases, baseline):
        transitions = Counter()
        changes = defaultdict(list)
        for case in cases:
            a, b = (case["arms"][key] for key in (baseline, "wide_regularized"))
            transitions[f"{a['classification']}->{b['classification']}"] += 1
            for key in ("frame_count", "elapsed_ms", "travel", "physical_travel"):
                changes[key].append(b[key] - a[key])
            if a["physical_error"] is not None and b["physical_error"] is not None:
                changes["shared_absolute_physical_error"].append(
                    abs(b["physical_error"]) - abs(a["physical_error"])
                )
        return dict(
            transitions=dict(transitions),
            changes={
                key: dict(n=len(values), median=float(np.median(values))) for key, values in changes.items()
            },
        )

    return {
        condition: dict(
            arms=arms_for(cases),
            by_field={
                field: arms_for([r for r in cases if r["field"] == field])
                for field in sorted({r["field"] for r in cases})
            },
            regularized_vs={
                base: comparison(cases, base) for base in ("staged_retry", "wide_retry", "wide_symmetric")
            },
        )
        for condition, cases in grouped.items()
    }


def run(output, binary, seeds, fields, offsets, conditions, timing=Timing()):
    if (
        not seeds
        or not set(seeds) <= set(SEEDS)
        or len(set(seeds)) != len(seeds)
        or not fields
        or not set(fields) <= scenes.FAMILIES.keys()
        or len(set(fields)) != len(fields)
        or not conditions
        or not set(conditions) <= CONDITIONS.keys()
        or len(set(conditions)) != len(conditions)
        or not offsets
        or max(map(abs, offsets)) > 500
        or len(set(offsets)) != len(offsets)
    ):
        raise ValueError("Invalid development shard")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    binary = binary.resolve(strict=True)
    modules = (
        bridge,
        coarse_focus,
        scenes,
        paired,
        profiles,
        recovery_static,
        recovery_width,
        relative_focus,
        scenarios,
        classic,
    )
    paths = [Path(__file__), binary, *(Path(m.__file__) for m in modules)]
    hashes = {str(p): profiles.sha(p) for p in paths}
    if hashes[str(Path(coarse_focus.__file__))] != classic.FINAL_POLICY:
        raise ValueError("The staged policy changed from the frozen comparison")
    plan = dict(
        dev_only=True,
        seed_bank=SEEDS,
        shard_seeds=seeds,
        fields=fields,
        offsets=offsets,
        directions={s: directions(s) for s in seeds},
        conditions={c: asdict(CONDITIONS[c]) for c in conditions},
        sources=hashes,
        timing=asdict(timing),
        weather=dict(
            type="stationary OU",
            horizon_ms=Environment.horizon_ms,
            interpolation_interval_ms=Environment.interval_ms,
            correlation_seconds=Environment.correlation_s,
            seeing_log_scale=Environment.seeing_scale,
            transmission_log_scale=Environment.transmission_scale,
            drift_steps_per_second=Environment.drift_steps_per_second,
        ),
        frames=FRAME_CAP,
        travel_steps=TRAVEL_CAP,
        offsets_nominal="from 10000, not oracle focus",
        mechanical="Increasing calibration: applied in [command, command+gap]; physical initial offset 0 increasing, +gap decreasing.",
        noise="Paired latent series and a common noise seed by field, seed and exposure midpoint millisecond. Exposure sampled at midpoint.",
        time_model="Serial move, command, settle, exposure and readout. Computation and preload are outside simulated time.",
        optics="Existing field-specific nominal focus, symmetric width law, and rendered Gaussian, Moffat and pupil profiles. No additional phase shift or optical skew.",
        retries="Primary failure is returned to initial command. Reuse only identical previously acquired stage/command/repeat frames.",
        scoring="Physical and command errors against true focus at terminal time. Initial-epoch physical error and physical restoration also reported.",
    )
    profiles.dump(output / "protocol.json", plan)
    solver = coarse_focus.RustBridge(binary, output / "focus-bridge")
    rows = []
    with (output / "sweeps.jsonl").open("x") as f:
        for seed in seeds:
            load, drift = directions(seed)
            for field in fields:
                for offset in offsets:
                    for condition in conditions:
                        conf = CONDITIONS[condition]
                        label = f"s{seed}_{field}_o{offset:+d}_{condition}".replace("+", "p").replace("-", "m")
                        scene = Scene(scenes.FAMILIES[field], seed, conf, drift)
                        detector = Detector(binary, output)
                        timeline = Timeline(profiles.START + offset, timing, conf.backlash_gap_steps, load)
                        fixed, fixed_receipt = wide(scene, detector, timeline.fork(), label + "_wide")
                        adaptive, staged_receipt = staged(scene, detector, solver, timeline, label + "_staged")
                        row = dict(
                            field=field,
                            seed=seed,
                            offset=offset,
                            condition=condition,
                            arms=dict(fixed, **adaptive),
                            wide=fixed_receipt,
                            staged=staged_receipt,
                        )
                        print(json.dumps(row, allow_nan=False), file=f, flush=True)
                        metrics = {
                            arm: {k: v for k, v in result.items() if k not in ("frame_ids", "path", "motion")}
                            for arm, result in row["arms"].items()
                        }
                        rows.append(dict(field=field, condition=condition, arms=metrics))
                        print(label, flush=True)
    if any(profiles.sha(Path(p)) != expected for p, expected in hashes.items()):
        raise ValueError("Source changed during benchmark")
    profiles.dump(output / "summary.json", summarize(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--suite", choices=("smoke", "full"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS)
    parser.add_argument("--fields", nargs="+", choices=scenes.FAMILIES)
    parser.add_argument("--offsets", type=int, nargs="+")
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS)
    args = parser.parse_args()
    small = args.suite == "smoke"
    run(
        args.output,
        args.binary,
        args.seeds or (SEEDS[:1] if small else SEEDS),
        args.fields or (SMOKE_FIELDS if small else tuple(scenes.FAMILIES)),
        args.offsets or ((200,) if small else DEFAULT_OFFSETS),
        args.conditions or (SMOKE_CONDITIONS if small else tuple(CONDITIONS)),
    )


if __name__ == "__main__":
    main()
