"""Causal fixed-bank study of loading the first and last wide-scan moves."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from . import bridge, landing_check, paired_focus, profile_sweeps as profiles, relative_focus
from . import backlash_study as terminal_study
from . import progressive_focus as progressive
from . import tracked_prefix, trajectory_focus as sim
from . import traditional_focus as classic

HYPOTHETICAL_BOUND = 60
MARGIN = HYPOTHETICAL_BOUND + 5
OVERSIZED_MARGINS = (125, 250, 300)
TIMING = sim.Timing()


def first_route(start, margin):
    """Require room for a full ascending grid and a direct return before motion."""
    stations = classic.grid(start, progressive.STATIONS, progressive.STEP)
    first = stations[0]
    if margin < 0 or first - margin < 0 or stations[-1] > 50000:
        return None
    entries = [first - margin, first] if margin else [first]
    first_move = classic.route([start], entries)
    return_path = classic.route(first_move, [*stations, start])
    return first_move if classic.travel(return_path) <= sim.TRAVEL_CAP else None


def capture_stream(seed, start, gap, margin, wait_ms=0):
    """Return a live scan state and its lazy chronological acquisition stream."""
    route = first_route(start, margin)
    if route is None:
        raise ValueError("First-scan preload cannot fit the grid and return reserve")
    history = sim.Timeline(start, TIMING, gap, sim.directions(seed)[0])

    def events():
        for target in route[1:]:
            history.move(target)
        history.clock["experimental_wait"] += wait_ms
        for x in classic.grid(start, progressive.STATIONS, progressive.STEP):
            history.move(x)
            for repeat in range(sim.EXPOSURES):
                yield history.exposure("coarse", repeat)

    return history, events()


def snapshots(row, gap, loaded):
    seed, start = row["seed"], profiles.START + row["offset"]
    delay = first_delay(seed, start, gap)
    _, captures = capture_stream(seed, start, gap, MARGIN if loaded else 0, 0 if loaded else delay)
    return list(captures)


def first_delay(seed, start, gap):
    _, loaded = capture_stream(seed, start, gap, MARGIN)
    _, direct = capture_stream(seed, start, gap, 0)
    return next(loaded)["exposure_mid_ms"] - next(direct)["exposure_mid_ms"]


def frame_name(row, gap, capture, index):
    # The loaded route is optically identical to a time-matched path once the
    # latter has taken up its gap. Keep only one verified sensor image.
    identity = 0 if capture["applied"] == capture["commanded"] else gap
    return landing_check.event_id(row, identity, index)


def signature(capture):
    return (
        capture["applied"], capture["commanded"], capture["exposure_start_ms"],
        capture["exposure_mid_ms"], capture["readout_end_ms"],
    )


def prepare(archive, output):
    output.mkdir()
    entries = []
    expected = {}
    inputs = None
    for row, _, inputs in landing_check.cases(archive):
        case = terminal_study.key(row)
        scene = terminal_study.world(*case[:3])
        control = snapshots(row, landing_check.GAPS[-1], True)
        baseline = [signature(event) for event in control]
        prepared = {}
        for gap in landing_check.GAPS:
            loaded = snapshots(row, gap, True)
            if [signature(event) for event in loaded] != baseline or any(
                event["direction"] != 1 or event["slack"] != 0 for event in loaded
            ):
                raise ValueError("Fully loaded scan changed with actual play")
            for index, events in enumerate(zip(loaded, snapshots(row, gap, False), strict=True)):
                primary, matched = events
                if signature(primary)[1:] != signature(matched)[1:]:
                    raise ValueError("Waiting control did not match loaded acquisition timing")
                for capture in (primary, matched):
                    ident = frame_name(row, gap, capture, index)
                    if ident not in prepared:
                        frame, _ = scene.render(ident, capture)
                        entries.extend(bridge.write_inputs([frame], output))
                        prepared[ident] = (signature(capture), frame.input_hashes())
                        expected[ident] = None
                    elif prepared[ident][0] != signature(capture):
                        raise ValueError("Different sensor geometry was deduplicated")
                    elif index in (0, 6):
                        # Independently rerender representative shared frames.
                        frame, _ = scene.render(ident, capture)
                        if frame.input_hashes() != prepared[ident][1]:
                            raise ValueError("Matched simulated sensor input changed")
        print(case, len(prepared), flush=True)
    manifest = bridge.write_methods_manifest(entries, output, [sim.scenes.BGE_METHOD], write_maps=False)
    protocol = json.loads(Path(next(p for p in inputs if p.endswith("protocol.json"))).read_bytes())
    binaries = {p: value for p, value in protocol["sources"].items() if not p.endswith(".py")}
    if len(binaries) != 1:
        raise ValueError("Unknown archived Rust detector")
    profiles.dump(output / "prepare.json", dict(
        binary_sha256=next(iter(binaries.values())), manifest_sha256=profiles.sha(manifest),
        expected=expected, archive_sha256=inputs, sources={Path(__file__).name: profiles.sha(Path(__file__))},
    ))


def acquire(row, gap, loaded, store, widths, cache):
    seed, start = row["seed"], profiles.START + row["offset"]
    delay = first_delay(seed, start, gap)
    history, captures = capture_stream(seed, start, gap, MARGIN if loaded else 0, 0 if loaded else delay)
    acquired = []

    def observations():
        for index, capture in enumerate(captures):
            ident = frame_name(row, gap, capture, index)
            if ident not in cache:
                manifest, entry = store[ident]
                image, masks = bridge.load_case(manifest, entry)
                cache[ident] = image, dict(masks, saturated=image >= entry["saturation_adu"])
            image, masks = cache[ident]
            found = dict(position=capture["commanded"], **widths[ident])
            acquired.append((found, image, masks))
            history.frames.append(ident)
            yield found, image, masks

    decision, _ = tracked_prefix.decide(start, observations())
    if decision is not None:
        return history, decision, decision["position"]
    registered = tracked_prefix.register(acquired)
    info = dict(
        positions=classic.grid(start, progressive.STATIONS, progressive.STEP), path=history.path,
        frame_ids=history.frames, frame_count=len(history.frames),
    )
    result = paired_focus.matched_grid(*(
        relative_focus.landing(info, relative_focus.refit(measures, two_sided=True, regularized=True), False)
        for measures in ([m for m, _, _ in acquired], registered)
    ))
    return history, None, result["best_position"]


def reconstruct_prefix(row, gap, count, margin):
    seed, start = row["seed"], profiles.START + row["offset"]
    history, frames = capture_stream(seed, start, gap, margin)
    for index in range(count):
        event = next(frames)
        history.frames.append(frame_name(row, gap, event, index))
    return history


def reserve_only(row, gap, count, target, margin):
    """Check the motion envelope for a fixed scan length and focus request."""
    start = profiles.START + row["offset"]
    if first_route(start, margin) is None:
        return dict(refusal="scan_return_reserve", elapsed_ms=0, exposures=0, travel=0)
    history = reconstruct_prefix(row, gap, count, margin)
    finished, best, action = landing_check.execute(history, target, margin)
    reason = "original_decline" if target is None else "terminal_reserve" if best is None else None
    return dict(
        refusal=reason, elapsed_ms=finished.ms, exposures=len(finished.frames),
        travel=classic.travel(finished.path), action=action,
    )


def acquired_landing(case, history, target):
    landed, best, action = landing_check.execute(history, target, MARGIN)
    return landing_check.outcome(case, landed, best, action)


def previous_receipt(folder):
    summary = json.loads((folder / "summary.json").read_bytes())
    records = terminal_study.verified(folder / "landing-check.jsonl", summary["data_sha256"])
    results = {}
    for row in terminal_study.json_lines(records):
        code = (terminal_study.key(row), row["gap"])
        if code in results:
            raise ValueError("Duplicate terminal-only record")
        results[code] = row
    return records, results


def summarize(rows):
    all_stats = {}
    for gap in landing_check.GAPS:
        selected = [r for r in rows if r["gap"] == gap]
        stellar = [r for r in selected if sim.scenes.FAMILIES[r["field"]].offset is not None]
        blank = [r for r in selected if sim.scenes.FAMILIES[r["field"]].offset is None]
        stats = {}
        for arm in ("terminal_only", "matched_time_terminal_only", "first_and_final"):
            outcomes = [r["arms"][arm] for r in stellar]
            optical = [r["optical"]["area_percent"] for r in outcomes if r["optical"] is not None]
            passes = sum(v <= 5 for v in optical)
            stats[arm] = dict(
                starts=len(stellar), pass_area5=passes, conditional_pass_rate=passes / len(optical) if optical else None,
                declined=sum(r["target"] is None for r in outcomes), landed=len(optical),
                blank_false_landings=sum(r["arms"][arm]["target"] is not None for r in blank),
                original_scan_declines=sum(r["requests"][arm] is None for r in stellar),
                terminal_reserve_declines=sum(
                    r["requests"][arm] is not None and r["arms"][arm]["target"] is None for r in stellar
                ),
                mean_seconds=float(np.mean([r["elapsed_ms"] for r in outcomes]) / 1000),
                mean_exposures=float(np.mean([r["exposures"] for r in outcomes])),
                mean_travel=float(np.mean([r["travel"] for r in outcomes])),
                max_travel=max(r["travel"] for r in outcomes),
                median_area=float(np.median(optical)) if optical else None,
                p90_area=float(np.quantile(optical, .90)) if optical else None,
                gained=sum(
                    landing_check.area_pass(r["arms"][arm]) and not landing_check.area_pass(r["arms"]["terminal_only"])
                    for r in stellar
                ),
                lost=sum(
                    landing_check.area_pass(r["arms"]["terminal_only"]) and not landing_check.area_pass(r["arms"][arm])
                    for r in stellar
                ),
            )
        stats["oversized_cost_only"] = {}
        for margin in OVERSIZED_MARGINS:
            costs = [r["oversized_cost_only"][margin] for r in stellar]
            stats["oversized_cost_only"][margin] = dict(
                scan_preflight_refusals=sum(r["refusal"] == "scan_return_reserve" for r in costs),
                terminal_preflight_refusals=sum(r["refusal"] == "terminal_reserve" for r in costs),
                original_declines=sum(r["refusal"] == "original_decline" for r in costs),
                mean_travel=float(np.mean([r["travel"] for r in costs])),
                mean_seconds=float(np.mean([r["elapsed_ms"] for r in costs]) / 1000),
                max_travel=max(r["travel"] for r in costs),
            )
        all_stats[gap] = stats
    return all_stats


def assess(archive, prepared, measured, previous, output):
    prep, manifest = landing_check.read_prepared(prepared)
    response = json.loads(measured.read_bytes())
    widths = response["widths"]
    entries = {entry["id"]: (manifest, entry) for entry in bridge.read_manifest(manifest)["cases"]}
    if (
        widths.keys() != prep["expected"].keys() or widths.keys() != entries.keys()
        or response["binary_sha256"] != prep["binary_sha256"]
        or response["prepare_sha256"] != profiles.sha(prepared / "prepare.json")
    ):
        raise ValueError("Prepared images and Rust measurements differ")
    prior_path, prior = previous_receipt(previous)
    output.mkdir()
    records = output / "scan-preload.jsonl"
    rows = []
    with records.open("x") as stream:
        for original, _, inputs in landing_check.cases(archive):
            if prep["archive_sha256"] != inputs:
                raise ValueError("Scan inputs changed after preparation")
            case = terminal_study.key(original)
            cache = {}
            common, common_decision, request = acquire(original, landing_check.GAPS[-1], True, entries, widths, cache)
            for gap in landing_check.GAPS:
                loaded = reconstruct_prefix(original, gap, len(common.frames), MARGIN)
                if loaded.frames != common.frames or loaded.ms != common.ms:
                    raise ValueError("Fully loaded prefix changed across gaps")
                matched, matched_decision, matched_request = acquire(original, gap, False, entries, widths, cache)
                unpadded = prior[case, gap]
                arms = dict(
                    terminal_only=unpadded["arms"]["preload65"],
                    matched_time_terminal_only=acquired_landing(case, matched, matched_request),
                    first_and_final=acquired_landing(case, loaded, request),
                )
                record = dict(
                    seed=case[1], field=case[2], offset=case[3], gap=gap, arms=arms,
                    requests=dict(terminal_only=unpadded["chosen"], matched_time_terminal_only=matched_request,
                                  first_and_final=request),
                    scan_decisions=dict(terminal_only=unpadded["decision"], matched_time_terminal_only=matched_decision,
                                        first_and_final=common_decision),
                    first_move_wait_ms=first_delay(case[1], profiles.START + case[3], gap),
                    oversized_cost_only={
                        m: reserve_only(original, gap, len(loaded.frames), request, m) for m in OVERSIZED_MARGINS
                    },
                )
                print(json.dumps(record, allow_nan=False, separators=(",", ":")), file=stream)
                rows.append(record)
            stream.flush()
            print(case, flush=True)
    if len(rows) != len(prior):
        raise ValueError("Tracked follow-up and first-flank runs have different rosters")
    result = summarize(rows)
    metrics = [
        {k: v for k, v in stats["first_and_final"].items() if k not in {"gained", "lost"}}
        for stats in result.values()
    ]
    if any(stats != metrics[0] for stats in metrics):
        raise ValueError("First-and-final loading produced different outcomes across modeled gaps")
    profiles.dump(output / "summary.json", dict(
        dev_only=True, runtime_eligible=False, hypothetical_bound_steps=HYPOTHETICAL_BOUND, margin_steps=MARGIN,
        data_sha256=profiles.sha(records), previous_sha256=profiles.sha(prior_path),
        prepare_sha256=profiles.sha(prepared / "prepare.json"), widths_sha256=profiles.sha(measured),
        source_sha256=profiles.sha(Path(__file__)), summary=result,
    ))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    phases = cli.add_subparsers(dest="phase", required=True)
    for function, args in (
        (prepare, ("archive", "output")),
        (assess, ("archive", "prepared", "measured", "previous", "output")),
    ):
        phase = phases.add_parser(function.__name__)
        for name in args:
            phase.add_argument(name, type=Path)
        phase.set_defaults(function=function)
    options = vars(cli.parse_args())
    options.pop("phase")
    options.pop("function")(**options)
