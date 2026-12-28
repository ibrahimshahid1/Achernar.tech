"""Budget-aware prefix decisions on the archived first-loaded wide scan."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import islice
import json
from math import floor
from pathlib import Path

import numpy as np

from . import backlash_study as study
from . import bridge, landing_check, paired_focus, profile_sweeps as profiles, relative_focus
from . import progressive_focus as progressive
from . import scan_preload
from . import tracked_prefix, trajectory_approach as approach, trajectory_focus as sim
from . import traditional_focus as classic

POLICIES = (
    "original", "first_consensus", "edge_consensus", "edge_registered",
    "first_relative_consensus", "edge_relative_consensus", "edge_relative_persistent",
)
REGISTERED_CONFIDENCE = 0.95
RELATIVE_CONFIDENCE = 0.90
MIN_POSITIONS = 7
MIN_FLANKS = 2


@dataclass(frozen=True)
class Choice:
    target: int | None
    source: str
    station: int


def supported(candidate):
    return candidate is not None and candidate["flanks"] >= MIN_FLANKS and candidate["positions"] >= MIN_POSITIONS


def consensus(raw, registered):
    if not (supported(raw) and supported(registered)):
        return None
    if abs(raw["optimum"] - registered["optimum"]) > progressive.AGREEMENT:
        return None
    return floor((raw["optimum"] + registered["optimum"]) / 2 + 0.5)


def persistent_registered(raw, previous, current):
    if not supported(current) or not supported(previous) or current["r_squared"] < REGISTERED_CONFIDENCE:
        return None
    if abs(previous["optimum"] - current["optimum"]) > progressive.AGREEMENT:
        return None
    if raw is not None and abs(raw["optimum"] - current["optimum"]) > progressive.AGREEMENT:
        return None
    return current["best_position"]


def relative_candidate(frames):
    """Use the full-policy fit on a prefix with two measured flanks."""
    stations = classic.station_medians(classic.station_columns(frames))
    if len(stations) < MIN_POSITIONS:
        return None
    fit = relative_focus.refit(frames, two_sided=True, regularized=True)
    if (
        fit["best_position"] is None or fit["r_squared"] < RELATIVE_CONFIDENCE
        or abs(fit["shift"]) > progressive.AGREEMENT
    ):
        return None
    optimum = fit["optimum"]
    flanks = min(sum(x < optimum for x in stations), sum(x > optimum for x in stations))
    return dict(fit, flanks=flanks, positions=len(stations)) if flanks >= MIN_FLANKS else None


def feasible(path, target, load):
    _, accepted, _ = approach.plan(path, target, load, scan_preload.MARGIN)
    return accepted == target


def at_budget_edge(path, target, load, next_station):
    """Price the known next move while holding today's command target fixed."""
    if target is None or not feasible(path, target, load):
        return False
    hypothetical = classic.route(path, [next_station])
    direct_return = classic.route(hypothetical, [path[0]])
    return classic.travel(direct_return) > sim.TRAVEL_CAP or not feasible(hypothetical, target, load)


def original_choice(previous_raw, raw, previous_tracked, tracked, station):
    if progressive.stable(previous_raw, raw):
        return Choice(raw["best_position"], "single", station)
    if progressive.stable(previous_tracked, tracked) and all(
        a is None or abs(a["optimum"] - b["optimum"]) <= progressive.AGREEMENT
        for a, b in ((previous_raw, previous_tracked), (raw, tracked))
    ):
        return Choice(tracked["best_position"], "tracking", station)
    return None


def full_fallback(history, grid, acquired):
    info = dict(positions=grid, frame_ids=history.frames, frame_count=len(history.frames), path=history.path)
    candidates = [
        relative_focus.landing(info, relative_focus.refit(rows, two_sided=True, regularized=True), False)
        for rows in ([m for m, _, _ in acquired], tracked_prefix.register(acquired))
    ]
    return paired_focus.matched_grid(*candidates)["best_position"]


def decide(history, stream):
    """Advance once per sampled station, sharing only the already seen prefix."""
    grid = classic.grid(history.start, progressive.STATIONS, progressive.STEP)
    acquired = []
    choices = {}
    previous_raw = previous_tracked = None
    previous_relative_raw = previous_relative_tracked = None
    iterator = iter(stream)
    for station, position in enumerate(grid, start=1):
        block = list(islice(iterator, sim.EXPOSURES))
        if len(block) != sim.EXPOSURES or any(m["position"] != position for m, _, _ in block):
            raise ValueError("Missing or out-of-order station")
        acquired.extend(block)
        if station < 6:
            continue
        if station == progressive.STATIONS:
            fallback = Choice(full_fallback(history, grid, acquired), "full", station)
            for policy in POLICIES:
                choices.setdefault(policy, (fallback, history.fork()))
            break
        raw_rows = [record for record, _, _ in acquired]
        tracked_rows = tracked_prefix.register(acquired)
        raw = progressive.candidate(raw_rows)
        tracked = progressive.candidate(tracked_rows)
        common = original_choice(previous_raw, raw, previous_tracked, tracked, station)
        if common is not None:
            for policy in POLICIES:
                choices.setdefault(policy, (common, history.fork()))
            break

        agree = consensus(raw, tracked)
        registered = persistent_registered(raw, previous_tracked, tracked)
        relative_raw = relative_candidate(raw_rows)
        relative_tracked = relative_candidate(tracked_rows)
        relative_agreement = consensus(relative_raw, relative_tracked)
        relative_persistence = next((
            p for p in (
                persistent_registered(relative_tracked, previous_relative_raw, relative_raw),
                persistent_registered(relative_raw, previous_relative_tracked, relative_tracked),
            ) if p is not None and at_budget_edge(history.path, p, history.initial_load, grid[station])
        ), None)
        support = {
            "first_consensus": (agree, agree is not None and feasible(history.path, agree, history.initial_load)),
            "edge_consensus": (agree, at_budget_edge(history.path, agree, history.initial_load, grid[station])),
            "edge_registered": (
                registered, at_budget_edge(history.path, registered, history.initial_load, grid[station])
            ),
            "first_relative_consensus": (
                relative_agreement,
                relative_agreement is not None and feasible(history.path, relative_agreement, history.initial_load),
            ),
            "edge_relative_consensus": (
                relative_agreement, at_budget_edge(history.path, relative_agreement, history.initial_load, grid[station])
            ),
            "edge_relative_persistent": (relative_persistence, relative_persistence is not None),
        }
        for policy, (target, allowed) in support.items():
            if allowed and policy not in choices:
                choices[policy] = Choice(target, policy, station), history.fork()
        previous_raw, previous_tracked = raw, tracked
        previous_relative_raw, previous_relative_tracked = relative_raw, relative_tracked
    return choices


def observe(row, gap, manifest, frames, widths):
    seed, start = row["seed"], profiles.START + row["offset"]
    history, simulated = scan_preload.capture_stream(seed, start, gap, scan_preload.MARGIN)

    def stream():
        for index, event in enumerate(simulated):
            ident = scan_preload.frame_name(row, gap, event, index)
            entry = frames[ident]
            image, masks = bridge.load_case(manifest, entry)
            excluded = dict(masks, saturated=image >= entry["saturation_adu"])
            history.frames.append(ident)
            yield dict(position=event["commanded"], **widths[ident]), image, excluded

    return history, stream()


def previous_results(folder):
    metadata = json.loads((folder / "summary.json").read_bytes())
    path = study.verified(folder / "scan-preload.jsonl", metadata["data_sha256"])
    records = {
        (r["seed"], r["field"], r["offset"], r["gap"]): r for r in study.json_lines(path)
    }
    return path, records


def describe(choice, outcome):
    optical = outcome["optical"]
    return dict(
        outcome, requested=choice.target, source=choice.source, station=choice.station,
        optical_pass=landing_check.area_pass(outcome),
        within25=optical is not None and abs(optical["mid_error"]) <= 25,
    )


def summarize(rows):
    stats = {}
    for gap in landing_check.GAPS:
        stellar = [r for r in rows if r["gap"] == gap and sim.scenes.FAMILIES[r["field"]].offset is not None]
        blank = [r for r in rows if r["gap"] == gap and sim.scenes.FAMILIES[r["field"]].offset is None]
        reference = [r["outcomes"]["original"] for r in stellar]
        group = {}
        for policy in POLICIES:
            landed = [r["outcomes"][policy] for r in stellar]
            measured = [r["optical"]["area_percent"] for r in landed if r["optical"] is not None]
            rescued = [
                (a, b) for a, b in zip(landed, reference, strict=True)
                if a["target"] is not None and b["target"] is None and b["requested"] is not None
            ]
            group[policy] = dict(
                starts=len(stellar), landed=len(measured), declined=len(stellar) - len(measured),
                total_pass=sum(r["optical_pass"] for r in landed),
                conditional_pass=sum(r["optical_pass"] for r in landed) / len(measured) if measured else None,
                limited_terminal_refusals=sum(r["requested"] is not None and r["target"] is None for r in landed),
                no_fit=sum(r["requested"] is None for r in landed),
                triggered=sum(r["source"] == policy for r in landed),
                newly_landed_from_original_budget_refusal=len(rescued),
                newly_passing_from_original_budget_refusal=sum(a["optical_pass"] for a, _ in rescued),
                newly_wrong_25_from_original_budget_refusal=sum(not a["within25"] for a, _ in rescued),
                false_starless=sum(r["outcomes"][policy]["target"] is not None for r in blank),
                relative_gains=sum(a["optical_pass"] and not b["optical_pass"] for a, b in zip(landed, reference, strict=True)),
                relative_losses=sum(b["optical_pass"] and not a["optical_pass"] for a, b in zip(landed, reference, strict=True)),
                over25=sum(r["target"] is not None and not r["within25"] for r in landed),
                mean_elapsed_seconds=float(np.mean([r["elapsed_ms"] for r in landed]) / 1000),
                mean_travel=float(np.mean([r["travel"] for r in landed])),
                mean_exposures=float(np.mean([r["exposures"] for r in landed])),
                median_optical_pct=float(np.median(measured)) if measured else None,
                p90_optical_pct=float(np.quantile(measured, .9)) if measured else None,
            )
        stats[gap] = group
    return stats


def run(archive, first_loaded, output):
    prepared = first_loaded / "inputs"
    measured = first_loaded / "detector" / "widths.json"
    previous, original = previous_results(first_loaded / "results")
    prep, manifest = landing_check.read_prepared(prepared)
    detected = json.loads(measured.read_bytes())
    entries = {r["id"]: r for r in bridge.read_manifest(manifest)["cases"]}
    if (
        detected["prepare_sha256"] != profiles.sha(prepared / "prepare.json")
        or detected["binary_sha256"] != prep["binary_sha256"]
        or detected["widths"].keys() != entries.keys()
    ):
        raise ValueError("Unverified measured first-loaded scan")
    output.mkdir()
    path = output / "reserve-focus.jsonl"
    rows = []
    with path.open("x") as stream:
        for case_row, _, inputs in landing_check.cases(archive):
            if inputs != prep["archive_sha256"]:
                raise ValueError("Research archive changed")
            case = study.key(case_row)
            history, observed = observe(case_row, landing_check.GAPS[-1], manifest, entries, detected["widths"])
            decisions = decide(history, observed)
            for gap in landing_check.GAPS:
                outcome = {}
                for policy, (choice, snapshot) in decisions.items():
                    current = scan_preload.reconstruct_prefix(case_row, gap, len(snapshot.frames), scan_preload.MARGIN)
                    if current.frames != snapshot.frames or current.ms != snapshot.ms:
                        raise ValueError("Identical loaded prefix changed across gaps")
                    landed = scan_preload.acquired_landing(case, current, choice.target)
                    if policy == "original":
                        known = original[case[1], case[2], case[3], gap]
                        if known["arms"]["first_and_final"] != landed or known["requests"]["first_and_final"] != choice.target:
                            raise ValueError(f"Original loaded decision changed: {case}")
                    outcome[policy] = describe(choice, landed)
                record = dict(seed=case[1], field=case[2], offset=case[3], gap=gap, outcomes=outcome)
                rows.append(record)
                print(json.dumps(record, allow_nan=False, separators=(",", ":")), file=stream)
            stream.flush()
            print(case, flush=True)
    if len(rows) != len(original):
        raise ValueError("Incomplete paired comparison")
    profiles.dump(output / "summary.json", dict(
        dev_only=True, runtime_eligible=False, data_sha256=profiles.sha(path),
        previous_sha256=profiles.sha(previous), prepared_sha256=profiles.sha(prepared / "prepare.json"),
        measured_sha256=profiles.sha(measured), source_sha256=profiles.sha(Path(__file__)),
        min_flanks=MIN_FLANKS, min_positions=MIN_POSITIONS, persistence_confidence=REGISTERED_CONFIDENCE,
        exploratory_relative_confidence=RELATIVE_CONFIDENCE,
        summary=summarize(rows),
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("first_loaded", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    run(options.archive, options.first_loaded, options.output)
