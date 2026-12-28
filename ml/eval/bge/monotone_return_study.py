"""Preregistered paired replay of a loaded one-direction focus return."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import fine_return_study as baseline
from . import monotone_return as policy

IO = baseline.IO
CAPS = baseline.CAPS
OFFSETS = baseline.OFFSETS
METRICS = baseline.METRICS
DIRECTIONS = {"stable": 0, "rising_bias": 1, "falling_bias": -1}
FROZEN_FILES = ("summary.json", "protocol.json", "visits.jsonl")


def _definition(two_sided):
    paths = (
        Path(__file__),
        Path(policy.__file__),
        Path(baseline.__file__),
        Path(policy.fine.__file__),
        Path(baseline.quality.__file__),
    )
    return {
        "dev_only": True,
        "runtime_eligible": False,
        "source": {p.name: IO.sha(p) for p in paths},
        "strict_archive": baseline.tolerance.STRICT_DATA,
        "two_sided": {name: IO.sha(two_sided / name) for name in FROZEN_FILES},
        "caps": CAPS,
        "travel_cap": policy.fine.sim.TRAVEL_CAP,
        "offsets": OFFSETS,
        "probes": policy.PROBES,
        "repeats": policy.REPEATS,
        "metrics": METRICS,
        "minimum_normalized_bend": policy.MIN_BEND,
        "minimum_track_agreement": policy.MIN_AGREEMENT,
        "minimum_change": policy.fine.MIN_CHANGE,
        "reachable_steps": (policy.PROBES[-1], policy.MAX_ADVANCE),
        "policy": "guarded normalized quadratic; >=3 measured tracks; clamped command must improve "
        "fitted original command for >=75% of individual tracks; otherwise continue to original command",
        "residual_hypothesis": "constant bias through the loaded approach and all probe images",
        "stress_after_last_probe": {
            "direction_factors": DIRECTIONS,
            "ramp_motor_steps_per_bias_step": 3,
            "maximum_extra_bias_steps": policy.MAX_DRIFT,
        },
        "comparison": "stable only, matched by seed/field/start; same nine extra reads in common eligible subset",
    }


def register(two_sided, declaration):
    with declaration.open("x") as stream:
        json.dump(_definition(two_sided), stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def probe(scene, prefix, target, bias):
    h = prefix.fork()
    if h.applied != h.command or h.direction != 1:
        raise ValueError("Expected the already-loaded strict prefix")
    for command in policy.preload(h.path, target)[len(h.path) :]:
        h.move(command)
    stations, records = [], []
    first_reversals = None
    for delta in policy.PROBES:
        h.move(target + delta)
        first_reversals = h.reversals if first_reversals is None else first_reversals
        if h.direction != 1 or h.applied != h.command or h.reversals != first_reversals:
            raise ValueError("Probe must be made on the same loaded forward flank")
        begin = len(h.frames)
        stars, hashes = baseline.observe(scene, h, bias)
        stations.append(stars)
        records.extend(
            dict(event, image_sha256=digest) for event, digest in zip(h.frames[begin:], hashes, strict=True)
        )
    tracks = policy.fine.matched_tracks(*stations)
    return h, {metric: policy.decide(tracks, metric) for metric in METRICS}, records


def advance(h, command):
    result = h.fork()
    if command < h.command:
        raise ValueError("The delivery cannot reverse after the probes")
    result.move(command)
    if result.direction != 1 or result.applied != command or result.reversals != h.reversals:
        raise ValueError("Delivery left the loaded forward flank")
    return result


def _score(row, arrival, command, target, bias, direction):
    return baseline.score(row, arrival, policy.effective(command, target, bias, direction))


def _score_direct(row, archived, bias):
    target = archived["target"]
    if target is None:
        return {name: None for name in DIRECTIONS}
    return {
        name: _score(row, archived["elapsed_ms"], target, target, bias, direction)
        for name, direction in DIRECTIONS.items()
    }


def replay(row):
    bank = baseline.bank
    prefix, direct = baseline.restore(row)
    current = row[bank.CANDIDATE]
    target = current["target"]
    blank = bank.sim.scenes.FAMILIES[row["field"]].offset is None
    eligibility = {cap: policy.preflight(prefix.path, target, len(prefix.frames), cap) for cap in CAPS}
    visit = {
        "seed": row["seed"],
        "field": row["field"],
        "offset": row["offset"],
        "blank": blank,
        "target": target,
        "direct": baseline.movement(direct),
        "eligibility": eligibility,
        "trials": {},
    }
    if blank and target is not None:
        raise ValueError("Unexpected accepted blank in the frozen development bank")
    if (
        target is not None
        and baseline.tolerance.render_pair(row["seed"], row["field"], direct.ms, target) != current["optical"]
    ):
        raise ValueError("The reproduced nominal direct grade changed")
    scene = baseline.tolerance.scene_for(row["seed"], row["field"]) if target is not None else None
    for bias in OFFSETS:
        trial = {
            "baseline": _score_direct(row, current, bias),
            "original": _score_direct(row, row[bank.BASELINE], bias),
        }
        visit["trials"][bias] = trial
        if eligibility[max(CAPS)] != "probe":
            continue
        sweep, decisions, images = probe(scene, prefix, target, bias)
        waiting = advance(sweep, target)
        trial["images"] = images
        trial["sweep_path"] = sweep.path[len(prefix.path) :]
        trial["decisions"] = {name: asdict(value) for name, value in decisions.items()}
        trial["unadjusted_motion"] = baseline.movement(waiting)
        trial["grades"] = {}
        for metric, decision in decisions.items():
            final = advance(sweep, target + decision.steps)
            motion = baseline.movement(final)
            if motion["exposures"] - len(prefix.frames) != policy.EXTRA:
                raise ValueError("Unexpected probe exposure count")
            trial["grades"][metric] = {
                "motion": motion,
                "returns": {
                    name: {
                        "delivery": _score(row, final.ms, final.command, target, bias, direction),
                        "same_epoch": _score(row, final.ms, target, target, bias, direction),
                        "unadjusted": _score(row, waiting.ms, target, target, bias, direction),
                    }
                    for name, direction in DIRECTIONS.items()
                },
            }
    return visit


def _key(row):
    return row["seed"], row["field"], row["offset"]


def _archived(rows, archive):
    archived = [json.loads(line) for line in (archive / "visits.jsonl").read_text().splitlines()]
    indexed = {_key(row): row for row in archived}
    if len(indexed) != len(archived) or indexed.keys() != {_key(row) for row in rows}:
        raise ValueError("Two-sided roster does not match the monotone replay")
    for row in rows:
        other = indexed[_key(row)]
        if (row["blank"], row["direct"], row["target"]) != (other["blank"], other["direct"], other["target"]):
            raise ValueError("Two-sided and monotone direct trajectories differ")
    return indexed


def _pass(score):
    return bool(score and score["passed"])


def _visit_pair(row, other, cap, metric, scenario, bias):
    trial = row["trials"][bias]
    archived = other["trials"].get(str(bias))
    base = trial["baseline"][scenario]
    original = trial["original"][scenario]
    if trial["baseline"]["stable"] != (archived["baseline"] if archived else None):
        raise ValueError("Two-sided and monotone direct optical grades differ")
    action = row["eligibility"][cap]
    motion = row["direct"]
    results = {"delivery": base, "same_epoch": base, "unadjusted": base}
    probe_used = action == "probe"
    if probe_used:
        answer = trial["grades"][metric]
        motion, results = answer["motion"], answer["returns"][scenario]
        action = trial["decisions"][metric]["reason"]
    if motion["exposures"] > cap:
        raise ValueError("Executed sequence exceeded its policy exposure cap")

    two_sided_score = trial["baseline"]["stable"]
    two_sided_motion = row["direct"]
    old_probe = other["eligibility"][str(cap)] == "probe"
    if old_probe:
        answer = archived["grades"][metric]
        two_sided_score = answer["returns"]["stable"]["delivery"]
        two_sided_motion = answer["motion"]
    common = probe_used and old_probe
    if common and motion["exposures"] != two_sided_motion["exposures"]:
        raise ValueError("The common acquisition comparison must use equal exposures")
    if probe_used and motion["reversals"] > row["direct"]["reversals"]:
        raise ValueError("The monotone policy added a reversal compared with the direct return")
    return {
        "baseline": _pass(base),
        "original": _pass(original),
        "passed": _pass(results["delivery"]),
        "same_epoch": _pass(results["same_epoch"]),
        "unadjusted": _pass(results["unadjusted"]),
        "two_sided": _pass(two_sided_score),
        "common": common,
        "motion": motion,
        "two_sided_motion": two_sided_motion,
        "action": action,
        "probe": probe_used,
        "old_probe": old_probe,
        "extra_ms": motion["elapsed_ms"] - row["direct"]["elapsed_ms"],
        "field": row["field"],
    }


def _pair_summary(rows, scenario):
    refs = ("baseline", "original", "same_epoch", "unadjusted")
    out = {reference: baseline.paired(rows, reference) for reference in refs}
    if scenario == "stable":
        out["two_sided"] = baseline.paired(rows, "two_sided")
        common = [row for row in rows if row["common"]]
        out["same_nine_exposures"] = baseline.paired(common, "two_sided")
    return out


def _cost(records, field):
    if not records:
        return None
    return {
        k: {"mean": float(np.mean([v[field][k] for v in records])), "max": max(v[field][k] for v in records)}
        for k in ("exposures", "elapsed_ms", "travel", "reversals")
    }


def compare(rows, indexed, cap, metric, scenario):
    stars = [r for r in rows if not r["blank"]]
    by_bias = {
        bias: [_visit_pair(row, indexed[_key(row)], cap, metric, scenario, bias) for row in stars]
        for bias in OFFSETS
    }
    summary = {}
    for bias, records in by_bias.items():
        common = [row for row in records if row["common"]]
        probe_times = [row["extra_ms"] for row in records if row["probe"]]
        summary[bias] = {
            "comparisons": _pair_summary(records, scenario),
            "actions": dict(Counter(row["action"] for row in records)),
            "probes": len(probe_times),
            "two_sided_probes": sum(row["old_probe"] for row in records),
            "extra_ms_per_probe": float(np.mean(probe_times)) if probe_times else None,
            "cost": _cost(records, "motion"),
            "common_cost": _cost(common, "motion"),
            "two_sided_common_cost": _cost(common, "two_sided_motion") if scenario == "stable" else None,
            "by_field": {
                field: _pair_summary([row for row in records if row["field"] == field], scenario)
                for field in sorted({row["field"] for row in records})
            },
        }
    envelope = {}
    for limit in (0, 5, 10):
        groups = [records for bias, records in by_bias.items() if abs(bias) <= limit]
        paired = [
            {
                key: all(same[key] for same in visit)
                for key in (
                    "baseline",
                    "original",
                    "passed",
                    "same_epoch",
                    "unadjusted",
                    "two_sided",
                    "common",
                )
            }
            for visit in zip(*groups, strict=True)
        ]
        envelope[limit] = _pair_summary(paired, scenario)
    return {"signed": summary, "all_sampled": envelope}


def run(strict, two_sided, declaration, output):
    frozen = IO.load(declaration)
    actual = json.loads(json.dumps(_definition(two_sided)))
    if actual != frozen:
        raise ValueError("The registered rule, source or archive changed")
    originals = baseline.read(strict)
    indexed = _archived(
        [
            dict(
                r,
                blank=baseline.bank.sim.scenes.FAMILIES[r["field"]].offset is None,
                target=r[baseline.bank.CANDIDATE]["target"],
                direct=baseline.movement(baseline.restore(r)[1]),
            )
            for r in originals
        ],
        two_sided,
    )
    output.mkdir()
    IO.dump(output / "protocol.json", frozen)
    rows = []
    path = output / "visits.jsonl"
    with path.open("x") as stream:
        for index, row in enumerate(originals, 1):
            result = replay(row)
            rows.append(result)
            print(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False), file=stream)
            if index % 24 == 0:
                print(index, "starts replayed", flush=True)
    summary = {
        str(cap): {
            metric: {scenario: compare(rows, indexed, cap, metric, scenario) for scenario in DIRECTIONS}
            for metric in METRICS
        }
        for cap in CAPS
    }
    IO.dump(output / "summary.json", {"starts": len(rows), "visits_sha256": IO.sha(path), "arms": summary})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(dest="phase", required=True)
    declare = phases.add_parser("register")
    measure = phases.add_parser("run")
    for phase, inputs, function in (
        (declare, ("two_sided", "declaration"), register),
        (measure, ("strict", "two_sided", "declaration", "output"), run),
    ):
        for name in inputs:
            phase.add_argument(name, type=Path)
        phase.set_defaults(function=function)
    options = vars(parser.parse_args())
    options.pop("phase")
    options.pop("function")(**options)
