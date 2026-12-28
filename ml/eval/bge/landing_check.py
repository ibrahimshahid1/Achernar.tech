"""Causal synthetic replay of whole-scan backlash and a one-exposure landing check."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from itertools import product
import json
from pathlib import Path

import numpy as np

from . import aperture_shapes, bridge, recovery_width, tracked_prefix
from . import backlash_study as terminal_study
from . import profile_sweeps as profiles
from . import progressive_focus as progressive
from . import trajectory_approach as approach
from . import trajectory_focus as sim

SEEDS = sim.SEEDS[:4]
OFFSETS = (-300, 0, 300)
GAPS = (20, 40, 60)
NORMAL_PRELOAD = 25
CONSERVATIVE_PRELOAD = 65
HFR_FRACTION = 0.10
HFR_FLOOR = 0.02
MIN_MATCHED_STARS = 2


def cases(archive):
    inputs, shards, _ = terminal_study.verified_inputs(archive)
    selected = set(product(SEEDS, sim.scenes.FAMILIES, OFFSETS))
    for seed in SEEDS:
        prefixes, raw_path = shards[seed]
        decisions = {terminal_study.key(r): r for r in terminal_study.json_lines(prefixes)}
        for row in terminal_study.json_lines(raw_path):
            condition, *case = terminal_study.key(row)
            if condition != "all" or tuple(case) not in selected:
                continue
            selected.remove(tuple(case))
            yield row, decisions[terminal_study.key(row)], inputs
    if selected:
        raise ValueError("Incomplete archived roster")


@dataclass(frozen=True)
class Sample:
    index: int
    capture: dict
    saved: dict
    raw: dict

    @property
    def unchanged(self):
        return all(self.saved[k] == v for k, v in self.capture.items())


def wide_samples(row, gap):
    _, seed, _, offset = terminal_study.key(row)
    h = sim.Timeline(profiles.START + offset, sim.Timing(), gap, sim.directions(seed)[0])
    captures = row["wide"]["captures"]
    grid = progressive.classic.grid(h.start, progressive.STATIONS, progressive.STEP)
    stream = row["wide"]["raw_widths"]
    if len(stream) != progressive.FULL:
        raise ValueError("Incomplete full scan measurements")
    for index, raw in enumerate(stream):
        if raw["position"] != grid[index // sim.EXPOSURES]:
            raise ValueError("Unexpected archived grid position")
        h.move(raw["position"])
        saved = captures[raw["frame_id"]]
        event = h.exposure("coarse", index % sim.EXPOSURES)
        if any(saved[k] != value for k, value in event.items() if k not in {"applied", "slack"}):
            raise ValueError("Scan timeline or commanded positions differ")
        if gap == 20 and saved["applied"] != event["applied"]:
            raise ValueError("Original gap did not reproduce applied moves")
        yield Sample(index, event, saved, raw)


def event_id(row, gap, index):
    _, seed, field, offset = terminal_study.key(row)
    side = f"m{-offset}" if offset < 0 else f"p{offset}"
    return f"s{seed}_{field}_{side}_g{gap}_f{index}"


def render(row, gap, sample):
    case = terminal_study.key(row)
    scene = terminal_study.world(*case[:3])
    ident = event_id(row, gap, sample.index)
    frame, conditions = scene.render(ident, sample.capture)
    if any(
        sample.saved[k] is not None if v is None else abs(v - sample.saved[k]) > 1e-12
        for k, v in conditions.items()
    ):
        raise ValueError("Archived render weather or drift changed")
    if sample.unchanged and frame.input_hashes() != sample.saved["hashes"]:
        raise ValueError("Archived pixels or masks changed")
    return frame


def prepare(archive, output):
    output.mkdir()
    paths = []
    expected = {}
    source_inputs = None
    for row, _, source_inputs in cases(archive):
        for gap in GAPS:
            for sample in wide_samples(row, gap):
                # One fully unchanged check per start verifies that the same
                # binary still reports the archived widths on identical pixels.
                control = gap == 20 and sample.index == 20
                if sample.unchanged and not control:
                    continue
                frame = render(row, gap, sample)
                paths.extend(bridge.write_inputs([frame], output))
                expected[frame.id] = (
                    {k: sample.raw[k] for k in ("hfr", "star_count")} if control else None
                )
    manifest = bridge.write_methods_manifest(paths, output, [sim.scenes.BGE_METHOD], write_maps=False)
    protocol = json.loads(Path(next(p for p in source_inputs if p.endswith("protocol.json"))).read_bytes())
    binaries = {source: h for source, h in protocol["sources"].items() if not source.endswith(".py")}
    if len(binaries) != 1:
        raise ValueError("Unknown archived Rust detector")
    profiles.dump(output / "prepare.json", dict(
        binary_sha256=next(iter(binaries.values())), manifest_sha256=profiles.sha(manifest),
        expected=expected, sources={Path(__file__).name: profiles.sha(Path(__file__))},
        archive_sha256=source_inputs,
    ))
    print(f"prepared {len(paths)} changed or control inputs", flush=True)


def read_prepared(folder):
    prep = json.loads((folder / "prepare.json").read_bytes())
    manifest = terminal_study.verified(folder / "manifest.json", prep["manifest_sha256"])
    return prep, manifest


def measure(prepared, binary, work):
    """Run the original frozen Rust detector only on changed frames and controls."""
    prep, manifest = read_prepared(prepared)
    terminal_study.verified(binary, prep["binary_sha256"])
    work.mkdir()
    cases = json.loads(manifest.read_bytes())["cases"]
    for case in cases:
        bridge.load_case(manifest, case)
    destination = work / "rust"
    receipt = bridge.run_binary_timed(str(binary), manifest, destination, work / "rust.log", timeout_s=600)
    if receipt["returncode"]:
        raise RuntimeError((work / "rust.log").read_text())
    widths = {}
    for case in cases:
        ident = case["id"]
        result = bridge.read_output(destination, ident, sim.scenes.BGE_METHOD, case["width"], case["height"])
        if result["status"] != "completed":
            raise ValueError(f"Incomplete Rust measurement: {ident}")
        width = sim.scenes.observed_widths(result["json"], destination, manifest, case, False)["whole"]
        if prep["expected"][ident] is not None and width != prep["expected"][ident]:
            raise ValueError(f"Unchanged frame Rust result changed: {ident}")
        widths[ident] = width
    if widths.keys() != prep["expected"].keys():
        raise ValueError("Detector output roster differs")
    profiles.dump(work / "widths.json", dict(
        prepare_sha256=profiles.sha(prepared / "prepare.json"),
        binary_sha256=prep["binary_sha256"], widths=widths,
    ))


def acquisition(row, gap, widths, cache):
    """Feed the unchanged tracked policy only observations consumed so far."""
    _, seed, _, offset = terminal_study.key(row)
    history = sim.Timeline(profiles.START + offset, sim.Timing(), gap, sim.directions(seed)[0])
    acquired = []

    def observations():
        for sample in wide_samples(row, gap):
            position = sample.capture["commanded"]
            history.move(position)
            event = history.exposure("coarse", sample.capture["repeat"])
            if event != sample.capture:
                raise ValueError("Capture changed while evaluating its prefix")
            ident = event_id(row, gap, sample.index)
            geometry = (event["applied"], event["exposure_mid_ms"])
            if geometry not in cache:
                cache[geometry] = render(row, gap, sample)
            frame = cache[geometry]
            values = sample.raw if sample.unchanged else widths[ident]
            history.frames.append(ident)
            found = dict(position=position, hfr=values["hfr"], star_count=values["star_count"])
            masks = dict(frame.masks, saturated=frame.image >= frame.saturation_adu)
            acquired.append((found, frame.image, masks))
            yield found, frame.image, masks

    decision, _ = tracked_prefix.decide(history.start, observations())
    if decision is not None:
        return history, decision, decision["position"], acquired
    registered = tracked_prefix.register(acquired)
    info = dict(
        positions=progressive.classic.grid(history.start, progressive.STATIONS, progressive.STEP),
        path=history.path, frame_ids=history.frames, frame_count=len(history.frames),
    )
    from . import paired_focus as paired
    from .relative_focus import landing, refit

    best = paired.matched_grid(*(
        landing(info, refit(observed, two_sided=True, regularized=True), False)
        for observed in ([r for r, _, _ in acquired], registered)
    ))
    return history, None, best["best_position"], acquired


def batch_width(image, masks, center):
    """Measure one optically identified star at a fixed scan-derived location."""
    x, y = center
    half = 7
    ix, iy = round(x), round(y)
    if not half <= ix < image.shape[1] - half or not half <= iy < image.shape[0] - half:
        return None
    section = np.s_[iy-half:iy+half+1, ix-half:ix+half+1]
    if any(np.asarray(mask[section]).any() for mask in masks.values()):
        return None
    crop = image[section]
    yy, xx = np.indices(crop.shape, dtype=float)
    xx -= half + x - ix
    yy -= half + y - iy
    radius = np.hypot(xx, yy)
    annulus = (radius >= 5.5) & (radius <= 7.0)
    if not np.isfinite(crop).all() or annulus.sum() < 20:
        return None
    plane = np.stack([np.ones_like(xx), xx, yy], axis=-1)
    initial = np.linalg.lstsq(plane[annulus], crop[annulus], rcond=None)[0]
    diff = crop[annulus] - plane[annulus] @ initial
    noise = float(1.4826 * np.median(np.abs(diff - np.median(diff))))
    if noise <= 0:
        return None
    good = np.abs(diff - np.median(diff)) <= 3 * noise
    if good.sum() < 12:
        return None
    level = plane @ np.linalg.lstsq(plane[annulus][good], crop[annulus][good], rcond=None)[0]
    measured = aperture_shapes.paired_hfr(crop, level, np.full(crop.shape, noise))
    outcome = measured["fractional"]
    if (
        outcome["reason"] is not None or outcome["clipped"]
        or measured["core_flux"] is None or measured["core_flux"] < 20 * noise
        or measured["center_xy"] is None
        or np.linalg.norm(np.asarray(measured["center_xy"]) - [half + x - ix, half + y - iy]) > 1.5
    ):
        return None
    return outcome["hfr_px"]


def anchor_stars(acquired, target):
    """Freeze the reference station and stars before the feedback frame arrives."""
    station = min({m["position"] for m, _, _ in acquired}, key=lambda p: (abs(p-target), p))
    refs = [(m, im, masks) for m, im, masks in acquired if m["position"] == station]
    detected = recovery_width.measure_stage(
        [im for _, im, _ in refs], [masks for _, _, masks in refs], registered=True
    )
    stars = []
    for source in detected["tracks"]:
        center = source["x"], source["y"]
        measured = [batch_width(image, masks, center) for _, image, masks in refs]
        widths = [w for w in measured if w is not None]
        if len(widths) >= 2:
            stars.append((center, float(np.median(widths))))
    return station, stars


def hfr_gate(stars, image, masks):
    pairs = [(ref, batch_width(image, masks, point)) for point, ref in stars]
    ratios = [
        (now - ref) / max(HFR_FLOOR, HFR_FRACTION * ref)
        for ref, now in pairs if now is not None
    ]
    if len(ratios) < MIN_MATCHED_STARS:
        return dict(status="unobservable", matched=len(ratios), normalized_excess=None)
    value = float(np.median(ratios))
    return dict(status="reject" if value > 1 else "accept", matched=len(ratios), normalized_excess=value)


def execute(history, target, margin):
    route, landing, action = approach.plan(history.path, target, history.initial_load, margin)
    next_history = history.fork()
    for x in route[len(history.path):]:
        next_history.move(x)
    if next_history.path != route:
        raise ValueError("Executed motion differed from preflight")
    return next_history, landing, action


def outcome(case, history, landing, action, arrival=None):
    scene = terminal_study.world(*case[:3])
    time = history.ms if arrival is None else arrival
    optical = (
        terminal_study.optical_pair(case, time, history.applied)
        if landing is not None and scene.field.offset is not None else None
    )
    return dict(
        target=landing, applied=history.applied, arrival_ms=time, elapsed_ms=history.ms,
        exposures=len(history.frames), travel=progressive.classic.travel(history.path),
        reversals=history.reversals, action=action, optical=optical,
    )


def can_return(history):
    route = progressive.classic.route(history.path, [history.start])
    return progressive.classic.travel(route) <= sim.TRAVEL_CAP


def treatments(case, history, requested, acquired):
    normal, landed, action = execute(history, requested, NORMAL_PRELOAD)
    baseline = outcome(case, normal, landed, action)
    arms = {"preload25": baseline}
    conservative, loaded, action = execute(history, requested, CONSERVATIVE_PRELOAD)
    arms["preload65"] = outcome(case, conservative, loaded, action)
    gate = dict(status="no_landing", anchors=0, matched=0)
    if landed is None:
        arms.update(screen=baseline, reseat=baseline)
        return arms, gate
    if not can_return(normal):
        parked, _, _ = execute(history, None, NORMAL_PRELOAD)
        unavailable = outcome(case, parked, None, "check_return_budget")
        arms.update(screen=unavailable, reseat=unavailable)
        return arms, dict(gate, status="return_budget")

    station, stars = anchor_stars(acquired, landed)
    checked = normal.fork()
    if len(checked.frames) + 1 > sim.FRAME_CAP:
        raise ValueError("Landing check exceeded the exposure cap")
    event = checked.exposure("verify", 0)
    ident = f"check_{case[1]}_{case[2]}_{profiles.START + case[3]}"
    checked.frames.append(ident)
    scene = terminal_study.world(*case[:3])
    frame, _ = scene.render(ident, event)
    masks = dict(frame.masks, saturated=frame.image >= frame.saturation_adu)
    gate = dict(hfr_gate(stars, frame.image, masks), anchors=len(stars), station=station)
    if gate["status"] == "accept":
        accepted = outcome(case, checked, landed, "check_accepted", arrival=normal.ms)
        arms.update(screen=accepted, reseat=accepted)
        return arms, gate

    parked, _, action = execute(checked, None, NORMAL_PRELOAD)
    unavailable = outcome(case, parked, None, action)
    arms.update(screen=unavailable, reseat=unavailable)
    if gate["status"] == "reject":
        repaired, target, action = execute(checked, landed, CONSERVATIVE_PRELOAD)
        if target is not None and not can_return(repaired):
            arms["reseat"] = outcome(case, parked, None, "reseat_return_budget")
        else:
            action = "reseat_unconfirmed" if target is not None else action
            arms["reseat"] = outcome(case, repaired, target, action)
    return arms, gate


def area_pass(outcome):
    return outcome["optical"] is not None and outcome["optical"]["area_percent"] <= 5


def summary(rows):
    stellar = [row for row in rows if sim.scenes.FAMILIES[row["field"]].offset is not None]
    blank = [row for row in rows if sim.scenes.FAMILIES[row["field"]].offset is None]
    counts = {}
    base_passes = [area_pass(r["arms"]["preload25"]) for r in stellar]
    for name in rows[0]["arms"]:
        selected = [r["arms"][name] for r in stellar]
        passes = [area_pass(r) for r in selected]
        area = [r["optical"]["area_percent"] for r in selected if r["optical"] is not None]
        counts[name] = dict(
            starts=len(stellar), pass_area5=sum(passes), decline=sum(r["target"] is None for r in selected),
            blank_false_landings=sum(r["arms"][name]["target"] is not None for r in blank),
            landed=len(area), conditional_pass_rate=sum(passes) / len(area) if area else None,
            observed_confirmations=sum(r["action"] == "check_accepted" for r in selected),
            unconfirmed_reseats=sum(r["action"] == "reseat_unconfirmed" for r in selected),
            return_budget_refusals=sum(r["action"] in {"check_return_budget", "reseat_return_budget"} for r in selected),
            optical_gains=sum(a and not b for a, b in zip(passes, base_passes, strict=True)),
            optical_losses=sum(b and not a for a, b in zip(passes, base_passes, strict=True)),
            median_area=float(np.median(area)) if area else None,
            p90_area=float(np.quantile(area, .90)) if area else None,
            mean_exposures=float(np.mean([r["exposures"] for r in selected])),
            mean_seconds=float(np.mean([r["elapsed_ms"] for r in selected]) / 1000),
            mean_travel=float(np.mean([r["travel"] for r in selected])),
        )
    counts["gate"] = {
        state: dict(
            n=sum(r["gate"]["status"] == state for r in stellar),
            passed_ungated=sum(r["gate"]["status"] == state and area_pass(r["arms"]["preload25"]) for r in stellar),
        )
        for state in ("no_landing", "return_budget", "unobservable", "reject", "accept")
    }
    return counts


def assess(archive, prepared, measured, output):
    prep, _ = read_prepared(prepared)
    received = json.loads(measured.read_bytes())
    if (
        received["prepare_sha256"] != profiles.sha(prepared / "prepare.json")
        or received["binary_sha256"] != prep["binary_sha256"]
        or received["widths"].keys() != prep["expected"].keys()
    ):
        raise ValueError("Unverified incremental width results")
    widths = received["widths"]
    rows = {gap: [] for gap in GAPS}
    output.mkdir()
    landings = output / "landing-check.jsonl"
    with landings.open("x") as stream:
        for archived, original, inputs in cases(archive):
            if prep["archive_sha256"] != inputs:
                raise ValueError("The scan archive changed after preparation")
            case = terminal_study.key(archived)
            cache = {}
            for gap in GAPS:
                history, decision, requested, acquired = acquisition(archived, gap, widths, cache)
                arms, gate = treatments(case, history, requested, acquired)
                baseline = arms["preload25"]
                if gap == 20:
                    expected = original["early"]
                    actual = [baseline[k] for k in ("target", "exposures", "elapsed_ms", "travel", "reversals")]
                    if (
                        decision != original["decision"]
                        or actual != [expected[k] for k in ("position", "frames", "time_ms", "travel", "reversals")]
                    ):
                        raise ValueError(f"Original tracked policy changed on {case}")
                result = dict(
                    condition=case[0], seed=case[1], field=case[2], offset=case[3],
                    gap=gap, scan_frames=len(history.frames), scan_end_ms=history.ms,
                    chosen=requested, decision=decision, arms=arms, gate=gate,
                )
                rows[gap].append(result)
                print(json.dumps(result, allow_nan=False, separators=(",", ":")), file=stream)
            stream.flush()
            print(case, flush=True)
    profiles.dump(output / "summary.json", dict(
        dev_only=True, runtime_eligible=False, hfr_relative_gate=HFR_FRACTION, hfr_floor_px=HFR_FLOOR,
        minimum_matched_stars=MIN_MATCHED_STARS, summary={gap: summary(rows[gap]) for gap in GAPS},
        data_sha256=profiles.sha(landings), incremental_widths_sha256=profiles.sha(measured),
        prepare_sha256=profiles.sha(prepared / "prepare.json"),
        sources={Path(__file__).name: profiles.sha(Path(__file__))},
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="phase", required=True)
    for function, arguments in (
        (prepare, ("archive", "output")),
        (measure, ("prepared", "binary", "work")),
        (assess, ("archive", "prepared", "measured", "output")),
    ):
        entry = sub.add_parser(function.__name__)
        for argument in arguments:
            entry.add_argument(argument, type=Path)
        entry.set_defaults(function=function)
    args = vars(parser.parse_args())
    args.pop("phase")
    args.pop("function")(**args)
