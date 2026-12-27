"""Rebuild star tracks using the acquired prefix of a simulated wide sweep.

Re-render and verify every image given to tracking. The policy receives
only a forward stream of commanded positions, raw measurements, detector
pixels and exclusion masks. Full-grid tracks can inform only the fallback.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict
from itertools import islice, product
from pathlib import Path
from time import process_time_ns

import numpy as np

from . import profile_sweeps as io
from . import progressive_focus as raw
from . import recovery_width
from . import trajectory_focus as sim

CONDITIONS = ("ideal", "all")


def register(acquired):
    pixels = [p for _, p, _ in acquired]
    masks = [m for _, _, m in acquired]
    widths = recovery_width.measure_stage(pixels, masks, registered=True)["frames"]
    return [
        dict(position=r["position"], hfr=w["hfr"], star_count=w["star_count"])
        for (r, _, _), w in zip(acquired, widths, strict=True)
    ]


def decide(start, stream):
    """Commit before scoring. No retrospective width can authorize a stop."""
    if type(start) is not int or not 400 <= start <= 49600:
        raise ValueError("Invalid start for wide grid")
    seen = []
    events = []
    prior = previous = None
    iterator = iter(stream)
    for k, x in enumerate(raw.classic.grid(start, raw.STATIONS, raw.STEP), start=1):
        block = list(islice(iterator, sim.EXPOSURES))
        if len(block) != sim.EXPOSURES or any(m["position"] != x for m, _, _ in block):
            raise ValueError("Incomplete or out-of-order station")
        seen.extend(block)
        if k == raw.STATIONS:
            return None, events
        if k < 6:
            continue
        current = raw.candidate([r for r, _, _ in seen])
        begin = process_time_ns()
        tracked = raw.candidate(register(seen))
        elapsed = process_time_ns() - begin
        events.append(dict(station=k, single=current, tracking=tracked, cpu_ns=elapsed))
        if raw.stable(prior, current):
            source, choice = "single", current
        elif raw.stable(previous, tracked) and all(
            a is None or abs(a["optimum"] - b["optimum"]) <= raw.AGREEMENT
            for a, b in ((prior, previous), (current, tracked))
        ):
            source, choice = "tracking", tracked
        else:
            prior, previous = current, tracked
            continue
        return dict(source=source, station=k, frames=len(seen), position=choice["best_position"]), events


def observations(row, scene):
    for raw_width in row["wide"]["raw_widths"]:
        name = raw_width["frame_id"]
        entry = row["wide"]["captures"][name]
        frame, _ = scene.render(name, entry)
        if frame.input_hashes() != entry["hashes"] or entry["commanded"] != raw_width["position"]:
            raise ValueError("Image regeneration failed")
        mask = dict(frame.masks, saturated=frame.image >= frame.metadata["saturation_adu"])
        yield {k: raw_width[k] for k in ("position", "hfr", "star_count")}, frame.image, mask


def replay(row):
    sign = sim.directions(row["seed"])[1]
    scene = sim.Scene(sim.scenes.FAMILIES[row["field"]], row["seed"], sim.CONDITIONS[row["condition"]], sign)
    decided, events = decide(io.START + row["offset"], observations(row, scene))
    receipt = raw.score_decision(row, decided, sim.Timing())
    reference = raw.replay(row)
    if (
        reference["full"] != receipt["full"]
        or receipt["early"]["frames"] > reference["early"]["frames"]
        or (decided and decided["source"] == "single" and reference["early"] != receipt["early"])
    ):
        raise ValueError("Raw decision changed")
    return dict(receipt, single=reference["early"], events=events)


def sources():
    modules = (raw, raw.approach, sim, recovery_width, raw.classic, raw.relative_focus)
    return {p.name: io.sha(p) for p in [Path(__file__), *(Path(m.__file__) for m in modules)]}


def cases(seeds):
    return set(product(seeds, sim.scenes.FAMILIES, sim.DEFAULT_OFFSETS, CONDITIONS))


def key(r):
    return r["seed"], r["field"], r["offset"], r["condition"]


def run(folder, output):
    protocol = folder / "protocol.json"
    sweeps = folder / "sweeps.jsonl"
    design = json.loads(protocol.read_bytes())
    seeds = design["shard_seeds"]
    if (
        design["dev_only"] is not True
        or design["timing"] != asdict(sim.Timing())
        or not seeds
        or not set(seeds) <= set(sim.SEEDS)
        or any(io.sha(Path(p)) != h for p, h in design["sources"].items())
    ):
        raise ValueError("Unexpected simulation inputs")
    expected = cases(seeds)
    inputs = {str(p): io.sha(p) for p in (protocol, sweeps)}
    code = sources()
    output.mkdir(parents=True, exist_ok=False)
    path = output / "prefixes.jsonl"
    with path.open("x") as f, sweeps.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["condition"] not in CONDITIONS:
                continue
            if key(row) not in expected:
                raise ValueError("Duplicate or unknown start")
            expected.remove(key(row))
            print(json.dumps(replay(row), allow_nan=False, separators=(",", ":")), file=f, flush=True)
    if expected or code != sources() or any(io.sha(Path(p)) != h for p, h in inputs.items()):
        raise ValueError("Incomplete or changed replay")
    io.dump(
        output / "receipt.json",
        dict(dev_only=True, runtime_eligible=False, sources=code, inputs=inputs, records=io.sha(path)),
    )


def summarize(rows):
    results = raw.summary(rows)
    versus_single = raw.summary([dict(r, full=r["single"]) for r in rows])
    cpu = [sum(event["cpu_ns"] for event in r["events"]) / 1e6 for r in rows]
    stop = Counter((r["decision"] or {}).get("source", "full") for r in rows)
    early, full = results["early"], results["full"]
    return dict(
        **results,
        versus_single=versus_single,
        stops_including_blanks=dict(stop),
        tracking_cpu_ms_including_blanks=np.quantile(cpu, [0.5, 0.95]).tolist(),
        efficient=10 * early["frames"] <= 9 * full["frames"]
        and early["correct"] >= full["correct"]
        and early["wrong"] <= full["wrong"]
        and early["false_blank"] == 0,
    )


def assess(folders, verified, approach, output):
    baseline = json.loads(verified.read_bytes())
    original = json.loads(approach.read_bytes())
    path = verified.with_name("decisions.jsonl")
    if (
        baseline["source"] != io.sha(Path(raw.__file__))
        or baseline["baseline"] != io.sha(approach)
        or original["source"] != io.sha(Path(raw.approach.__file__))
        or baseline["decisions"] != io.sha(path)
        or not baseline["dev_only"]
        or baseline["runtime_eligible"]
    ):
        raise ValueError("Unverified comparison")
    required = cases(sim.SEEDS)
    with path.open() as src:
        controls = {key(r): r for r in map(json.loads, src) if r["condition"] in CONDITIONS}
    if set(controls) != required:
        raise ValueError("Incomplete controls")
    seen = {}
    receipts = {}
    inputs = {}
    for folder in folders:
        receipt = folder / "receipt.json"
        info = json.loads(receipt.read_bytes())
        scores = folder / "prefixes.jsonl"
        if (
            info["sources"] != sources()
            or info["records"] != io.sha(scores)
            or not info["dev_only"]
            or info["runtime_eligible"]
            or any(io.sha(Path(p)) != v for p, v in info["inputs"].items())
        ):
            raise ValueError("Changed tracked replay")
        receipts[str(receipt)] = io.sha(receipt)
        inputs.update(info["inputs"])
        with scores.open() as src:
            for row in map(json.loads, src):
                k = key(row)
                if (
                    k not in required
                    or k in seen
                    or (row["full"], row["single"]) != (controls[k]["full"], controls[k]["early"])
                ):
                    raise ValueError("Mismatched paired replay")
                seen[k] = row
    if seen.keys() != required or inputs != original["inputs"]:
        raise ValueError("Incomplete comparison")
    results = {c: summarize([r for r in seen.values() if r["condition"] == c]) for c in CONDITIONS}
    io.dump(
        output,
        dict(
            dev_only=True,
            runtime_eligible=False,
            results=results,
            receipts=receipts,
            verified=io.sha(verified),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_subparsers(dest="cmd", required=True)
    trial = mode.add_parser("trial")
    trial.add_argument("folder", type=Path)
    trial.add_argument("output", type=Path)
    report = mode.add_parser("assess")
    report.add_argument("folders", nargs="+", type=Path)
    report.add_argument("--verified", required=True, type=Path)
    report.add_argument("--approach", required=True, type=Path)
    report.add_argument("--output", required=True, type=Path)
    args = vars(cli.parse_args())
    (run if args.pop("cmd") == "trial" else assess)(**args)
