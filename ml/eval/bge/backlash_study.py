"""Replay terminal backlash after a verified synthetic autofocus scan.

The scan's capture times, applied positions, measurements and fit are fixed.
An alternative gap acts only on subsequent motion from the observed scan-end
state. A new ideal and landed source are rendered at the same exposure midpoint.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import product
from math import exp
from pathlib import Path

import numpy as np

from . import profile_sweeps as profiles
from . import tracked_prefix
from . import trajectory_approach as approach
from . import trajectory_focus as sim

ARMS = ("tracked_stop", "wide_retry", "staged_retry")
CONDITIONS = ("ideal", "all")


@dataclass(frozen=True)
class Treatment:
    actual_gap: int
    margin: int
    residual: int = 0

    @property
    def name(self):
        return f"gap{self.actual_gap}_margin{self.margin}" + (
            f"_residual{self.residual:+d}" if self.residual else ""
        )


COMBINED = (
    *(Treatment(20, m) for m in (0, 10, 20, 25, 45, 65, 125, 250)),
    *(Treatment(40, m) for m in (0, 25, 45, 65)),
    *(Treatment(60, m) for m in (0, 25, 45, 65, 125, 250)),
    *(Treatment(60, 65, r) for r in (-15, -5, 5, 15)),
)


def json_lines(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


def verified(path, digest):
    if profiles.sha(path) != digest:
        raise ValueError(f"Changed research input: {path}")
    return path


def restore_prefix(history, captures, count):
    """Reconstruct the same chronological capture prefix of the wide scan."""
    prefix = sim.Timeline(history.start, history.timing, history.gap, history.initial_load)
    if not 0 < count <= len(history.frames):
        raise ValueError("Invalid prefix length")
    for frame_id in history.frames[:count]:
        capture = captures[frame_id]
        prefix.move(capture["commanded"])
        event = prefix.exposure(capture["stage"], capture["repeat"])
        if any(capture[key] != value for key, value in event.items()):
            raise ValueError("Archived exposure changed")
        prefix.frames.append(frame_id)
    if prefix.motion != history.motion[:len(prefix.motion)]:
        raise ValueError("Archived prefix motion changed")
    return prefix


def terminal(history, record, scene, treatment):
    """Apply a gap change at rest, then test the requested terminal route."""
    if not history.command <= history.applied <= history.command + treatment.actual_gap:
        raise ValueError("Post-scan gap is incompatible with the applied scan-end position")
    if history.frames != record["frame_ids"]:
        raise ValueError("Terminal replay lost scan exposures")
    fresh = history.fork()
    fresh.gap = treatment.actual_gap
    target = record["best_position"]
    if treatment.margin:
        route, best, action = approach.plan(fresh.path, target, fresh.initial_load, treatment.margin)
        for waypoint in route[len(fresh.path):-1]:
            fresh.move(waypoint)
        reason = record["reason"] if best == target else "approach_unavailable"
        shot = sim.landed(fresh, best, reason, scene)
        if shot["path"] != route or shot["best_position"] != best:
            raise ValueError("Terminal route changed after preflight")
        shot["action"] = action
    else:
        shot = sim.landed(fresh, target, record["reason"], scene)
        shot["action"] = "direct"
    motion = shot["motion"][len(history.motion):]
    path = shot["path"]
    if (
        shot["frame_ids"] != history.frames
        or shot["motion"][:len(history.motion)] != history.motion
        or path[:len(history.path)] != history.path
        or shot["travel"] > sim.TRAVEL_CAP
        or any(not 0 <= p <= 50000 for p in path)
        or any(not 0 <= m["applied"] <= 50000 for m in motion)
    ):
        raise ValueError("Invalid terminal trajectory")
    # This signed residual is an independent post-reversal placement error.
    # It is downstream of the geometric play model and moves no commands.
    directions = [history.direction, *(m["direction"] for m in motion)]
    reversed_positive = any(a == -1 and b == 1 for a, b in zip(directions, directions[1:]))
    residual = treatment.residual if shot["best_position"] is not None and reversed_positive else 0
    delivered = shot["applied_terminal"] + residual
    if not 0 <= delivered <= 50000:
        raise ValueError("Residual moved focus beyond the synthetic mechanical bounds")
    return shot, delivered, residual


@lru_cache(maxsize=256)
def world(condition, seed, field):
    return sim.Scene(sim.scenes.FAMILIES[field], seed, sim.CONDITIONS[condition], sim.directions(seed)[1])


def pixel_area(data):
    """Effective noise area of a single positive pixel-integrated source."""
    pixels = np.asarray(data, dtype=float)
    if np.min(pixels) < 0 or not np.isfinite(pixels).all() or np.max(pixels) <= 0:
        raise ValueError("Invalid pixel-integrated source")
    return float(pixels.sum() ** 2 / np.square(pixels).sum())


@lru_cache(maxsize=8192)
def areas(condition, seed, field, error, midpoint):
    scene = world(condition, seed, field)
    rng = np.random.default_rng([seed, scene.index, 980, midpoint])
    seeing = scene.environment.at(midpoint)[0] * exp(rng.normal(0.0, 0.035))
    centers = scene.centers + rng.uniform(-0.46, 0.46, 2)
    position = profiles.START + scene.field.offset + error
    psf = profiles.profile_parameters(scene.field, position, seeing, scene.angle)
    return np.asarray([pixel_area(profiles.render_source(psf, x, y, 1.0).data) for x, y in centers])


def optical_pair(key, arrival, delivered):
    condition, seed, field, _ = key
    scene = world(condition, seed, field)
    midpoint = arrival + sim.Timing().exposure_ms // 2
    error = delivered - scene.true_at(midpoint)
    actual = areas(condition, seed, field, error, midpoint)
    ideal = areas(condition, seed, field, 0.0, midpoint)
    percent = float(100 * np.median(actual / ideal - 1))
    return dict(midpoint_ms=midpoint, mid_error=error, actual=actual.tolist(), ideal=ideal.tolist(), area_percent=percent)


def evaluate(key, arm, history, record, treatment):
    scene = world(*key[:3])
    shot, delivered, residual = terminal(history, record, scene, treatment)
    target = shot["best_position"]
    truth = scene.true_at(shot["elapsed_ms"])
    error = delivered - truth if target is not None and truth is not None else None
    if error is None:
        status = shot["classification"]
    else:
        status = "correct" if abs(error) <= 25 else "wrong"
    return dict(
        condition=key[0], seed=key[1], field=key[2], offset=key[3], arm=arm,
        treatment=treatment.name, requested=record["best_position"], target=target,
        applied=shot["applied_terminal"], delivered=delivered, residual=residual,
        status=status, error=error, action=shot["action"], scan_gap=history.gap,
        frames=len(history.frames), scan_applied=history.applied, scan_command=history.command,
        scan_ms=history.ms, arrival_ms=shot["elapsed_ms"], travel=shot["travel"], reversals=shot["reversals"],
        final_direction=shot["terminal_direction"], terminal_path=shot["path"][len(history.path):],
        return_shift=shot["physical_restore_offset"],
        optical=optical_pair(key, shot["elapsed_ms"], delivered) if error is not None else None,
    )


def key(row, condition_key="condition"):
    return row[condition_key], row["seed"], row["field"], row["offset"]


def compare_archived(candidate, expected):
    """Check all baseline endpoints and the independent optical archive."""
    if (candidate["status"], candidate["arrival_ms"], candidate["error"]) != (
        expected["status"], expected["terminal_ms"], expected["error"]
    ):
        raise ValueError("Archived terminal outcome changed")
    data = candidate["optical"]
    if data is None:
        if "next" in expected:
            raise ValueError("Archived optical landing missing")
        return
    old = expected["next"]
    if (
        abs(data["mid_error"] - expected["mid_error"]) > 1e-9
        or abs(data["area_percent"] - old["percent"]) > 1e-9
        or any(not np.allclose(data[case], old[case], atol=1e-9, rtol=0) for case in ("actual", "ideal"))
    ):
        raise ValueError("Archived rendered optical result changed")


def verified_inputs(archive):
    online = archive / "online.json"
    optical = archive / "optical-receipt.json"
    online_meta = json.loads(online.read_bytes())
    optical_meta = json.loads(optical.read_bytes())
    sources = Path(__file__).parent
    for path, digest in optical_meta["sources"].items():
        source = archive if Path(path).name == "optical-replay.py" else sources
        verified(source / Path(path).name, digest)
    inputs = {str(p): profiles.sha(p) for p in (online, optical)}
    optical_rows = verified(archive / "optical-rows.jsonl", optical_meta["data"])
    inputs[str(optical_rows)] = optical_meta["data"]
    optical_reference = {
        (key(row, "setting"), row["arm"]): row
        for row in json_lines(optical_rows) if row["arm"] in ARMS
    }
    shards = {}
    for name, digest in online_meta["receipts"].items():
        archived = Path(name)
        receipt = verified(archive / archived.parent.name / archived.name, digest)
        meta = json.loads(receipt.read_bytes())
        if meta["sources"] != tracked_prefix.sources() or not meta["dev_only"] or meta["runtime_eligible"]:
            raise ValueError("Archived tracked-prefix provenance changed")
        prefixes = verified(receipt.with_name("prefixes.jsonl"), meta["records"])
        inputs.update({str(receipt): digest, str(prefixes): meta["records"]})
        for scan_name, scan_digest in meta["inputs"].items():
            scan = Path(scan_name)
            local = verified(archive / scan.parent.name / scan.name, scan_digest)
            inputs[str(local)] = scan_digest
            if local.name != "protocol.json":
                continue
            protocol = json.loads(local.read_bytes())
            for source, source_digest in protocol["sources"].items():
                # The detector binary authored the frozen archive. This
                # analysis does not run the binary or regenerate scan frames.
                if Path(source).suffix == ".py":
                    verified(sources / Path(source).name, source_digest)
            if protocol["timing"] != asdict(sim.Timing()) or len(protocol["shard_seeds"]) != 1:
                raise ValueError("Archived scan protocol changed")
            seed, = protocol["shard_seeds"]
            shards[seed] = (prefixes, local.with_name("sweeps.jsonl"))
    if shards.keys() != set(sim.SEEDS):
        raise ValueError("Missing tracked-prefix shards")
    return inputs, shards, optical_reference


def scan_arms(row, decision):
    condition, seed, _, _ = key(row)
    gap = sim.CONDITIONS[condition].backlash_gap_steps
    captures = row["wide"]["captures"]
    wide = row["arms"]["wide_retry"]
    wide_history = approach.restore(wide, captures, gap, sim.Timing())
    early = decision["decision"]
    if early is not None:
        history = restore_prefix(wide_history, captures, early["frames"])
        tracked = dict(best_position=early["position"], reason=None, frame_ids=history.frames)
    else:
        history = wide_history
        tracked = row["arms"]["wide_regularized"]
    staged = row["arms"]["staged_retry"]
    staged_history = approach.restore(staged, row["staged"]["captures"], gap, sim.Timing())
    return (history, tracked), (wide_history, wide), (staged_history, staged)


def optical_pass(row, cutoff=5):
    return row["optical"] is not None and row["optical"]["area_percent"] <= cutoff


def summarize(group, reference):
    stellar = [r for r in group if sim.scenes.FAMILIES[r["field"]].offset is not None]
    optical = [r["optical"]["area_percent"] for r in stellar if r["optical"] is not None]
    offered = [r for r in stellar if r["requested"] is not None]
    delivered = [r for r in offered if r["target"] is not None]
    withheld = [r for r in offered if r["target"] is None]
    compared = [(r, reference[key(r)]) for r in stellar]
    return dict(
        starts=len(stellar), acquired_candidates=len(offered), landed=len(delivered),
        original_declines=len(stellar) - len(offered), approach_unavailable=len(withheld),
        false_starless=sum(r["status"] == "false_starless" for r in group),
        shifted_returns=sum(r["return_shift"] not in (None, 0) for r in stellar),
        within_25=sum(r["status"] == "correct" for r in stellar),
        wrong_25=sum(r["status"] == "wrong" for r in stellar),
        pass_area={str(t): sum(optical_pass(r, t) for r in stellar) for t in (2, 5, 10, 20)},
        pass_5_by_field={
            f: sum(optical_pass(r) for r in stellar if r["field"] == f)
            for f in sorted({r["field"] for r in stellar})
        },
        gain_5=sum(optical_pass(r) and not optical_pass(b) for r, b in compared),
        lose_5=sum(optical_pass(b) and not optical_pass(r) for r, b in compared),
        median_area=float(np.median(optical)) if optical else None,
        p90_area=float(np.quantile(optical, 0.9)) if optical else None,
        landed_with_play=sum(r["applied"] != r["target"] for r in delivered),
        landed_with_residual=sum(r["residual"] != 0 for r in delivered),
        max_play=max((r["applied"] - r["target"] for r in delivered), default=None),
        mean_seconds=float(np.mean([r["arrival_ms"] for r in stellar]) / 1000),
        mean_terminal_seconds=float(np.mean([r["arrival_ms"] - r["scan_ms"] for r in stellar]) / 1000),
        mean_terminal_delta_vs_baseline_seconds=float(np.mean([
            r["arrival_ms"] - b["arrival_ms"] for r, b in compared
        ]) / 1000),
        mean_exposures=float(np.mean([r["frames"] for r in stellar])),
        mean_travel=float(np.mean([r["travel"] for r in stellar])),
        max_travel=max(r["travel"] for r in stellar),
    )


def run(archive, output):
    inputs, shards, reference = verified_inputs(archive)
    groups = defaultdict(list)
    output.mkdir()
    path = output / "landings.jsonl"
    with path.open("x") as stream:
        for seed in sim.SEEDS:
            prefixes, sweeps = shards[seed]
            decisions = {key(r): r for r in json_lines(prefixes)}
            expected = set(product(CONDITIONS, (seed,), sim.scenes.FAMILIES, sim.DEFAULT_OFFSETS))
            if decisions.keys() != expected:
                raise ValueError("Incomplete archive decision roster")
            for row in json_lines(sweeps):
                case = key(row)
                if case[0] not in CONDITIONS:
                    continue
                if case not in expected:
                    raise ValueError("Duplicate or unexpected archive scan")
                expected.remove(case)
                scene = world(*case[:3])
                baseline = Treatment(scene.environment.condition.backlash_gap_steps, 25)
                treatments = (baseline, Treatment(0, 0)) if case[0] == "ideal" else COMBINED
                decision = decisions[case]
                for arm, (history, record) in zip(ARMS, scan_arms(row, decision), strict=True):
                    for treatment in treatments:
                        result = evaluate(case, arm, history, record, treatment)
                        if treatment == baseline:
                            if scene.field.offset is not None:
                                compare_archived(result, reference[case, arm])
                            if arm == "tracked_stop":
                                saved = decision["early"]
                                if tuple(result[n] for n in ("target", "frames", "arrival_ms", "travel", "reversals")) != (
                                    saved["position"], saved["frames"], saved["time_ms"], saved["travel"], saved["reversals"]
                                ):
                                    raise ValueError("Archived tracked stop changed")
                        groups[case[0], arm, treatment].append(result)
                        print(json.dumps(result, allow_nan=False, separators=(",", ":")), file=stream)
            if expected:
                raise ValueError("Incomplete archive scan roster")
            stream.flush()
            print(f"{seed} complete", flush=True)

    tables = {condition: defaultdict(dict) for condition in CONDITIONS}
    for (condition, arm, treatment), group in groups.items():
        baseline = Treatment(sim.CONDITIONS[condition].backlash_gap_steps, 25)
        matched = {key(r): r for r in groups[condition, arm, baseline]}
        tables[condition][arm][treatment.name] = summarize(group, matched)
    for arm, count in zip(ARMS, (369, 310, 236), strict=True):
        baseline = tables["all"][arm]["gap20_margin25"]
        if (baseline["starts"], baseline["pass_area"]["5"]) != (392, count):
            raise ValueError("Combined-condition optical baseline failed")
    profiles.dump(output / "summary.json", dict(
        development=True, runtime_eligible=False, primary_area_threshold_percent=5,
        design="Fixed scan with a post-scan gap change or an independent signed residual after positive reversal",
        treatments={"ideal": [asdict(Treatment(0, 25)), asdict(Treatment(0, 0))],
                    "all": [asdict(t) for t in COMBINED]},
        sources={**tracked_prefix.sources(), Path(__file__).name: profiles.sha(Path(__file__))},
        input_sha256=inputs, data_sha256=profiles.sha(path), summary=tables,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    run(arguments.archive, arguments.output)
