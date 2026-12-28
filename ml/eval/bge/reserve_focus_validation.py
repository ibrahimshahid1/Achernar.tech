"""New balanced development bank for the frozen terminal-reserve rule."""

from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from . import backlash_study as optical
from . import bridge, landing_check, profile_sweeps as profiles, reserve_focus, scan_preload
from . import progressive_focus as progressive
from . import trajectory_focus as sim
from . import traditional_focus as classic

# random.Random(6418811).sample(range(1, 2**32), 8), drawn before any renders.
SEEDS = (3569640290, 4276140530, 2215769874, 1443828947, 3660652456, 2094919765, 2520746130, 2853434084)
OFFSETS = (-300, 0, 300)
ACTUAL_GAP = 60
BASELINE = "original"
CANDIDATE = "edge_relative_persistent"
BINARY_SHA256 = "b95d89c47318a7546c636dd4439c91ddaeee8070db2ba62a8c7c1f7b61eb9604"
FROZEN = {
    "reserve_focus.py": "ef9984047345d300408760d07ef13bcd68a76755623cd1b2a9ad96b1a81f01a1",
    "scan_preload.py": "3df37aa70f4f410a991724c8152ccc5b4fc2dfccfe45e41d269e4d1b0f4860b6",
    "landing_check.py": "b955972dffb719301d2a3086c6c2dd9a3b542a8ab6f30eaa0da3f9497653db01",
    "backlash_study.py": "4a25c5e66442de25ce2ea169ed53c51b144244278de8543e3a21088e881c8c9b",
}


def frozen_sources():
    root = Path(__file__).parent
    for name, digest in FROZEN.items():
        optical.verified(root / name, digest)
    return {
        **FROZEN,
        **{
            Path(m.__file__).name: profiles.sha(Path(m.__file__))
            for m in (sim, profiles, classic, progressive, reserve_focus.relative_focus,
                      reserve_focus.tracked_prefix, reserve_focus.paired_focus, sim.scenarios)
        },
        Path(__file__).name: profiles.sha(Path(__file__)),
    }


def directions(seed):
    i = SEEDS.index(seed)
    return (1 if i % 2 == 0 else -1), (1 if i // 2 % 2 == 0 else -1)


def case_scene(seed, field):
    _, drift = directions(seed)
    return sim.Scene(sim.scenes.FAMILIES[field], seed, sim.Condition(ACTUAL_GAP, True, True), drift)


def scan(seed, offset):
    start = profiles.START + offset
    load, _ = directions(seed)
    history = sim.Timeline(start, sim.Timing(), ACTUAL_GAP, load)
    route = scan_preload.first_route(start, scan_preload.MARGIN)
    if route is None:
        raise ValueError("Unable to preflight the standard first preload")
    grid = classic.grid(start, progressive.STATIONS, progressive.STEP)

    def capture():
        for waypoint in route[1:]:
            history.move(waypoint)
        for target in grid:
            history.move(target)
            for repeat in range(sim.EXPOSURES):
                exposure = history.exposure("coarse", repeat)
                if exposure["direction"] != 1 or exposure["applied"] != exposure["commanded"]:
                    raise ValueError("A validation exposure missed the increasing flank")
                yield exposure

    return history, capture()


def identify(seed, field, offset, index):
    return landing_check.event_id(dict(condition="all", seed=seed, field=field, offset=offset), 0, index)


def design():
    if set(SEEDS) & set(sim.SEEDS) or len(set(SEEDS)) != 8:
        raise ValueError("The validation bank is not independent of the original seed bank")
    return dict(
        dev_only=True, runtime_eligible=False, seed_draw="random.Random(6418811).sample(range(1, 2**32), 8)",
        seeds=SEEDS, directions={seed: directions(seed) for seed in SEEDS}, offsets=OFFSETS,
        fields=list(sim.scenes.FAMILIES), actual_gap=ACTUAL_GAP, margin=scan_preload.MARGIN,
        travel_limit=sim.TRAVEL_CAP, exposure_limit=progressive.FULL, optics_area_limit_pct=5,
        baseline=BASELINE, candidate=CANDIDATE, rust_detector_sha256=BINARY_SHA256,
        sources=frozen_sources(),
    )


def prepare(output):
    output.mkdir()
    declaration = design()
    declared = output / "design.json"
    profiles.dump(declared, declaration)
    entries = []
    for seed, field, offset in product(SEEDS, sim.scenes.FAMILIES, OFFSETS):
        scene = case_scene(seed, field)
        _, frames = scan(seed, offset)
        for index, capture in enumerate(frames):
            frame, _ = scene.render(identify(seed, field, offset, index), capture)
            entries.extend(bridge.write_inputs([frame], output))
        print(seed, field, offset, flush=True)
    if design() != declaration or len(entries) != len(SEEDS)*len(sim.scenes.FAMILIES)*len(OFFSETS)*progressive.FULL:
        raise ValueError("Validation bank inputs or source changed")
    manifest = bridge.write_methods_manifest(entries, output, [sim.scenes.BGE_METHOD], write_maps=False)
    profiles.dump(output / "prepare.json", dict(
        binary_sha256=BINARY_SHA256, manifest_sha256=profiles.sha(manifest),
        expected={entry["id"]: None for entry in entries}, design_sha256=profiles.sha(declared),
    ))


def fitted(seed, field, offset, manifest, entries, widths):
    history, simulated = scan(seed, offset)

    def observations():
        for i, capture in enumerate(simulated):
            ident = identify(seed, field, offset, i)
            item = entries[ident]
            image, masks = bridge.load_case(manifest, item)
            excluded = dict(masks, saturated=image >= item["saturation_adu"])
            history.frames.append(ident)
            yield dict(position=capture["commanded"], **widths[ident]), image, excluded

    results = reserve_focus.decide(history, observations())
    return {name: results[name] for name in (BASELINE, CANDIDATE)}


def optical_pair(scene, arrival, applied):
    """Score newly seeded sensor profiles with the frozen matched-midpoint metric."""
    from math import exp

    mid = arrival + sim.Timing().exposure_ms // 2
    error = applied - scene.true_at(mid)
    rng = np.random.default_rng([scene.seed, scene.index, 980, mid])
    seeing = scene.environment.at(mid)[0] * exp(rng.normal(0.0, 0.035))
    centers = scene.centers + rng.uniform(-0.46, 0.46, 2)

    def areas(delta):
        model = profiles.profile_parameters(
            scene.field, profiles.START + scene.field.offset + delta, seeing, scene.angle
        )
        return np.asarray([optical.pixel_area(profiles.render_source(model, x, y, 1.0).data) for x, y in centers])

    actual, ideal = areas(error), areas(0.0)
    return dict(midpoint_ms=mid, mid_error=error, actual=actual.tolist(), ideal=ideal.tolist(),
                area_percent=float(100 * np.median(actual / ideal - 1)))


def score(scene, choice, prefix):
    if len(prefix.frames) != choice.station * sim.EXPOSURES:
        raise ValueError("Focus decision consumed an inconsistent prefix")
    if choice.source == CANDIDATE:
        grid = classic.grid(prefix.start, progressive.STATIONS, progressive.STEP)
        if not reserve_focus.at_budget_edge(prefix.path, choice.target, prefix.initial_load, grid[choice.station]):
            raise ValueError("New validation decision was not at its measured target's budget edge")
    history, target, _ = landing_check.execute(prefix, choice.target, scan_preload.MARGIN)
    travel = static_travel(history)
    area = optical_pair(scene, history.ms, history.applied) if target is not None and scene.field.offset is not None else None
    return dict(
        source=choice.source, station=choice.station, target=target, requested=choice.target,
        exposures=len(history.frames), elapsed_ms=history.ms, travel=travel,
        optical=area, optical_pass=area is not None and area["area_percent"] <= 5,
        within25=area is not None and abs(area["mid_error"]) <= 25,
    )


def static_travel(history):
    distance = classic.travel(history.path)
    if (
        distance > sim.TRAVEL_CAP or len(history.frames) > progressive.FULL
        or any(not 0 <= position <= 50000 for position in history.path)
        or any(abs(a-b) > 500 for a, b in zip(history.path, history.path[1:]))
    ):
        raise ValueError("Validation trajectory exceeded its planned motion or exposure bounds")
    return distance


def transitions(rows):
    rows = list(rows)
    return dict(
        n=len(rows),
        baseline_pass=sum(r[BASELINE]["optical_pass"] for r in rows),
        candidate_pass=sum(r[CANDIDATE]["optical_pass"] for r in rows),
        gain=sum(r[CANDIDATE]["optical_pass"] and not r[BASELINE]["optical_pass"] for r in rows),
        loss=sum(r[BASELINE]["optical_pass"] and not r[CANDIDATE]["optical_pass"] for r in rows),
        newly_landed=sum(r[CANDIDATE]["target"] is not None and r[BASELINE]["target"] is None for r in rows),
        newly_declined=sum(r[CANDIDATE]["target"] is None and r[BASELINE]["target"] is not None for r in rows),
    )


def summary(rows):
    stellar = [r for r in rows if sim.scenes.FAMILIES[r["field"]].offset is not None]
    blank = [r for r in rows if sim.scenes.FAMILIES[r["field"]].offset is None]
    rates = {}
    for name in (BASELINE, CANDIDATE):
        outcomes = [r[name] for r in stellar]
        areas = [r["optical"]["area_percent"] for r in outcomes if r["optical"] is not None]
        passes = sum(a <= 5 for a in areas)
        rates[name] = dict(
            starts=len(stellar), landed=len(areas), pass_area5=passes, conditional_pass=passes / len(areas) if areas else None,
            declined=len(stellar) - len(areas), fit_declines=sum(r["requested"] is None for r in outcomes),
            terminal_reserve_declines=sum(r["requested"] is not None and r["target"] is None for r in outcomes),
            false_blanks=sum(r[name]["target"] is not None for r in blank),
            outside25=sum(r["target"] is not None and not r["within25"] for r in outcomes),
            median_area=float(np.median(areas)) if areas else None,
            p90_area=float(np.quantile(areas, .9)) if areas else None,
            mean_exposures=float(np.mean([r["exposures"] for r in outcomes])),
            mean_seconds=float(np.mean([r["elapsed_ms"] for r in outcomes]) / 1000),
            mean_travel=float(np.mean([r["travel"] for r in outcomes])),
            max_travel=max(r["travel"] for r in outcomes),
        )
    same_lands = [
        r[CANDIDATE]["optical"]["area_percent"] - r[BASELINE]["optical"]["area_percent"]
        for r in stellar if r[CANDIDATE]["optical"] is not None and r[BASELINE]["optical"] is not None
    ]
    changes = [r for r in stellar if r[BASELINE] != r[CANDIDATE]]
    return dict(
        arms=rates,
        transitions=transitions(stellar),
        paired_area_delta_both_landed=dict(n=len(same_lands), quantiles=np.quantile(same_lands, [0, .25, .5, .75, 1]).tolist())
        if same_lands else None,
        changed_starts=[
            {k: r[k] for k in ("seed", "field", "offset", BASELINE, CANDIDATE)}
            for r in changes
        ],
        by_seed={seed: transitions(r for r in stellar if r["seed"] == seed) for seed in SEEDS},
        by_field={
            f: transitions(r for r in stellar if r["field"] == f) for f in sorted({r["field"] for r in stellar})
        },
        by_offset={d: transitions(r for r in stellar if r["offset"] == d) for d in OFFSETS},
    )


def verify_design(declaration):
    actual = json.loads(json.dumps(design()))
    if actual != declaration:
        raise ValueError("Generation and assessment require the same frozen validation source")
    source = actual["sources"][Path(__file__).name]
    return dict(generation_source_sha256=source, assessment_source_sha256=source)


def assess(prepared, measured, output):
    prep, manifest = landing_check.read_prepared(prepared)
    design_path = optical.verified(prepared / "design.json", prep["design_sha256"])
    declaration = json.loads(design_path.read_bytes())
    source_pair = verify_design(declaration)
    detected = json.loads(measured.read_bytes())
    entries = {entry["id"]: entry for entry in bridge.read_manifest(manifest)["cases"]}
    if (
        entries.keys() != detected["widths"].keys()
        or detected["binary_sha256"] != BINARY_SHA256
        or detected["prepare_sha256"] != profiles.sha(prepared / "prepare.json")
    ):
        raise ValueError("Frozen Rust widths do not match the prepared sensor input")
    output.mkdir()
    path = output / "validation.jsonl"
    rows = []
    with path.open("x") as stream:
        for seed, field, offset in product(SEEDS, sim.scenes.FAMILIES, OFFSETS):
            scene = case_scene(seed, field)
            matched = fitted(seed, field, offset, manifest, entries, detected["widths"])
            output_row = dict(
                seed=seed, field=field, offset=offset,
                **{name: score(scene, *result) for name, result in matched.items()},
            )
            rows.append(output_row)
            print(json.dumps(output_row, allow_nan=False, separators=(",", ":")), file=stream, flush=True)
            print(seed, field, offset, flush=True)
    profiles.dump(output / "summary.json", dict(
        dev_only=True, runtime_eligible=False, design_sha256=profiles.sha(design_path),
        prepared_sha256=profiles.sha(prepared / "prepare.json"), measured_sha256=profiles.sha(measured),
        data_sha256=profiles.sha(path), sources=frozen_sources(), source_pair=source_pair, summary=summary(rows),
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    for function, args in ((prepare, ("output",)), (assess, ("prepared", "measured", "output"))):
        phase = phases.add_parser(function.__name__)
        for name in args:
            phase.add_argument(name, type=Path)
        phase.set_defaults(function=function)
    options = vars(parser.parse_args())
    options.pop("phase")
    options.pop("function")(**options)
