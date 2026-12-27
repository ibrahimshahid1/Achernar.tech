"""Run a self-contained synthetic comparison with the two offline Rust bridges.

The fixed and staged policies share a rendering seed and each acquisition
identifier. Re-rendering a shared exposure must reproduce its pixel hash.
A new output directory is required. This never sends hardware commands.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import coarse_focus, coarse_sweeps as scenes, profile_sweeps as profiles
from . import recovery_compare, recovery_static, recovery_sweeps as study, recovery_width
from . import traditional_focus as classic


class OriginalWidths:
    def __init__(self, cache):
        self.cache = cache

    def measure(self, field, seed, stage, positions):
        return self.cache.measure(field, seed, stage, positions, "whole")


def matched_grid(primary, secondary):
    """Compare two independent width estimators on one 17-position scan.

    If only one fit succeeded, preserve that decision. When both have
    solutions, require agreement within half a sampling interval and use
    their midpoint. The labels never take part in the decision.
    """
    if primary["path"][0] != secondary["path"][0]:
        raise ValueError("Different initial positions")
    start = primary["path"][0]
    for r in (primary, secondary):
        recovery_compare._check(r, start, 51, 2100)
        if r["positions"] != classic.grid(start, 17, 50) or r["frame_count"] != 51:
            raise ValueError("Expected a complete 17-position grid")
    if primary["frame_ids"] != secondary["frame_ids"]:
        raise ValueError("Different acquisition sequences")
    a, b = primary["best_position"], secondary["best_position"]
    if a is None or b is None:
        selected = b if a is None else a
        choice = "neither" if selected is None else "original" if b is None else "registered"
    elif abs(a - b) > 25:
        selected = None
        choice = "disagreement"
    else:
        selected = (a+b+1)//2
        choice = "midpoint"
    path = classic.route([start], primary["positions"])
    path = classic.route(path, [start if selected is None else selected])
    result = dict(best_position=selected, reason=choice if selected is None else None,
                  choice=choice, frame_ids=primary["frame_ids"], frame_count=51,
                  path=path, travel=classic.travel(path))
    recovery_compare._check(result, start, 51, 2100)
    return result


def original_stream(directory, binary, seeds, cohort):
    directory.mkdir()
    measurements = OriginalWidths(scenes.FrameCache(directory, binary, False, renderer=study.renderer(cohort)))
    for seed in seeds:
        stations = sorted({p for offset in study.starts(seed)
                           for p in classic.grid(profiles.START+offset, 17, 50)})
        for field in scenes.FAMILIES:
            measurements.measure(field, seed, "coarse", stations)
        print("Original measurements", seed, flush=True)
    cases = [(f"run_{i:03}", f, s, profiles.START+d) for i, (f, s, d) in enumerate(
        (f, s, d) for s in seeds for f in scenes.FAMILIES for d in study.starts(s))]
    solved = study.staged_search(cases, measurements, binary, directory)
    paired = directory / "paired-sweeps.jsonl"
    with paired.open("x") as stream:
        for key, field, seed, start in cases:
            def measure(stage, positions):
                return measurements.measure(field, seed, stage, positions)

            arms = {"sparse_recovery": classic._station_receipt(solved[key], start, 63, 2100)}
            for mode in classic.MODES:
                arms["static_17x50_"+mode] = classic.run_conventional(
                    start, measure, schedule="17x50", mode=mode, exposure_cap=63, travel_cap=2100)
            delta = scenes.FAMILIES[field].offset
            truth = profiles.START+delta if delta is not None else None
            record = dict(id=key, field=field, seed=seed, start_position=start,
                          offset=start-profiles.START, p0_true=truth,
                          arms={k: classic._score(v, truth) for k, v in arms.items()})
            print(json.dumps(record, allow_nan=False), file=stream)
    return paired


def summarize(out, seeds):
    def read(path):
        data = classic.read_rows(path)
        rows = {(r["field"], r["seed"], r["offset"]): r["arms"] for r in data}
        expected = {(f, s, d) for s in seeds for f in scenes.FAMILIES for d in study.starts(s)}
        if set(rows) != expected or len(rows) != len(data):
            raise ValueError("Incomplete or duplicate development sweep")
        return rows

    fixed = read(out/"all-models"/"paired.jsonl")
    staged = read(out/"comparison"/"paired.jsonl")
    results = []
    with (out/"paired.jsonl").open("x") as stream:
        for key, values in fixed.items():
            f, s, d = key
            arms = {k: values[k] for k in ("original_hyperbola", "registered_hyperbola", "retry_hyperbola")}
            arms.update({k: staged[key][k] for k in ("primary", "recovered", "hybrid")})
            joint = matched_grid(arms["original_hyperbola"], arms["registered_hyperbola"])
            delta = scenes.FAMILIES[f].offset
            truth = profiles.START+delta if delta is not None else None
            arms["joint"] = study._score(joint, truth)
            for arm in arms.values():
                recovery_compare._check(arm, profiles.START+d, 63, 2100)
                scored = study._score(arm, truth)
                if scored != arm:
                    raise ValueError("Inconsistent development outcome")
            row = dict(field=f, seed=s, offset=d, arms=arms)
            results.append(row)
            print(json.dumps(row, allow_nan=False), file=stream)
    return dict(all=study._summary(results),
                by_field={f: study._summary([r for r in results if r["field"] == f]) for f in scenes.FAMILIES})


def run(output, binary, cohort):
    seeds = study.COHORTS[cohort]
    binary = binary.resolve(strict=True)
    out = output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__), binary, *(Path(m.__file__) for m in (
        scenes, profiles, coarse_focus, recovery_compare, recovery_static, study, classic, recovery_width))]

    def hashes():
        return {p.name: profiles.sha(p) for p in sources}

    original = hashes()
    if original["coarse_focus.py"] != classic.FINAL_POLICY:
        raise ValueError("Expected the frozen guarded search policy")
    profiles.dump(out/"protocol.json", dict(
        synthetic_development=True, cohort=cohort, seeds=seeds, sources=original,
        rendering=study.rendering(cohort),
        fields=list(scenes.FAMILIES), starts_by_seed={s: study.starts(s) for s in seeds},
        frame_cap=63, step_cap=2100,
        accuracy_steps=25, secondary_steps=12.5, starless="any acceptance is false",
        primary=["original_hyperbola", "retry_hyperbola", "primary", "hybrid"],
        diagnostic="joint uses the midpoint of two hyperbolas within 25 steps or a sole successful fit"))
    paired = original_stream(out/"original", binary, seeds, cohort)
    registered = out/"registered"
    study.run(registered, binary, cohort, tuple(scenes.FAMILIES), registered=True, schedules=["17x50"])
    audit = recovery_compare.run(registered, paired, [paired.parent/"frame-cache.jsonl"], out/"comparison")
    recovery_static.run(registered, paired, out/"all-models")
    result = summarize(out, seeds)
    if hashes() != original:
        raise ValueError("Source changed during the comparison")
    profiles.dump(out/"summary.json", dict(result, audit=audit["audit"],
                                            protocol_sha256=profiles.sha(out/"protocol.json")))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--binary", type=Path, required=True)
    cli.add_argument("--cohort", choices=study.COHORTS, required=True)
    for name, report in run(**vars(cli.parse_args()))["all"].items():
        print(name, report["counts"], report["within_12p5"])
