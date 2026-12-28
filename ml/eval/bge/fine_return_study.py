"""Development replay of a measured, budget-limited local autofocus return."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np

from . import fine_return as fine
from . import landing_check
from . import landing_quality as quality
from . import reserve_focus_validation as bank
from . import reserve_tolerance as tolerance

CAPS = (51, 60)
OFFSETS = (-10, -5, 0, 5, 10)
RETURNS = {"stable": 1, "reset": 0, "opposite": -1}
METRICS = ("area", "hfr")
IO = bank.profiles
ARCHIVE = "615b176925090dc52248910966fd8b2e54c6f8c0386d94eb9ca298a73390abb4"


def read(directory):
    summary = bank.optical.verified(directory / "summary.json", ARCHIVE)
    path = bank.optical.verified(directory / "validation.jsonl", tolerance.STRICT_DATA)
    if IO.load(summary)["sources"] != bank.frozen_sources():
        raise ValueError("Different motion or optical simulation")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    expected = set(product(bank.SEEDS, bank.sim.scenes.FAMILIES, bank.OFFSETS))
    if len(rows) != len(expected) or {(r["seed"], r["field"], r["offset"]) for r in rows} != expected:
        raise ValueError("Unexpected development roster")
    return rows


def restore(row):
    """Replay only the stations already consumed by the frozen candidate."""
    record = row[bank.CANDIDATE]
    h, stream = bank.scan(row["seed"], row["offset"])
    if not 0 < record["exposures"] == 3 * record["station"] <= CAPS[0]:
        raise ValueError("Incomplete measured prefix")
    for _ in range(record["exposures"]):
        h.frames.append(next(stream))
    direct, landed, _ = landing_check.execute(h, record["requested"], fine.MARGIN)
    if (
        landed != record["target"]
        or direct.ms != record["elapsed_ms"]
        or bank.static_travel(direct) != record["travel"]
        or landed is not None
        and (direct.direction != 1 or direct.applied != landed)
    ):
        raise ValueError("Could not reproduce the frozen landing")
    return h, direct


def effective(position, residual):
    """Guard the simulated sensor seat, independently of command bounds."""
    if (
        type(residual) is not int
        or abs(residual) > fine.MAX_RESIDUAL
        or not 0 <= position + residual <= 50000
    ):
        raise ValueError("Out-of-range experimental landing")
    return position + residual


def observe(scene, timeline, bias):
    """The additive bias is used only to render the image, never to fit the curve."""
    repeats, hashes = [], []
    for i in range(fine.REPEATS):
        event = timeline.exposure("local", i)
        frame, _ = scene.render("local", dict(event, applied=effective(event["applied"], bias)))
        invalid = ~np.isfinite(frame.image) | (frame.image >= frame.metadata["saturation_adu"])
        for mask in frame.masks.values():
            invalid |= mask != 0
        repeats.append(quality.measure(frame.image, invalid, gain=IO.GAIN))
        hashes.append(bank.sim.scenarios.sha256_array(frame.image))
        timeline.frames.append(event)
    return quality.reference_tracks(repeats), hashes


def probe(scene, prefix, target, bias):
    timeline = prefix.fork()
    via = target - fine.STEP - fine.MARGIN
    for command in fine.classic.route(timeline.path, [via])[len(timeline.path) :]:
        timeline.move(command)
    stations, hashes = [], []
    for delta in fine.PROBES:
        timeline.move(target + delta)
        if timeline.applied != timeline.command or timeline.direction != 1:
            raise ValueError("Probe took place before clearing backlash")
        stars, receipts = observe(scene, timeline, bias)
        stations.append(stars)
        hashes.extend(receipts)
    tracks = fine.matched_tracks(*stations)
    decisions = {k: fine.decide(tracks, k) for k in METRICS}
    return (
        timeline,
        decisions,
        {
            "observed": [len(s) for s in stations],
            "hashes": hashes,
            "tracks": [[asdict(s) for s in track] for track in tracks],
        },
    )


def loaded(sweep, target):
    h = sweep.fork()
    for command in fine.return_route(h.command, target)[1:]:
        h.move(command)
    if h.applied != target or h.direction != 1 or h.command != target:
        raise ValueError("Unloaded final command")
    return h


def movement(h):
    travel = fine.classic.travel(h.path)
    if (
        travel > bank.sim.TRAVEL_CAP
        or len(h.frames) > max(CAPS)
        or any(not 0 <= p <= 50000 for p in h.path)
        or any(abs(a - b) > 500 for a, b in zip(h.path, h.path[1:]))
    ):
        raise ValueError("Invalid executed sequence")
    return {
        "exposures": len(h.frames),
        "elapsed_ms": h.ms,
        "travel": travel,
        "reversals": h.reversals,
        "last": h.command,
    }


def score(row, arrival, applied):
    result = tolerance.render_pair(row["seed"], row["field"], arrival, applied)
    return {"error": result["mid_error"], "area": result["area_percent"], "passed": tolerance.passes(result)}


def replay(row):
    prefix, direct = restore(row)
    old = row[bank.CANDIDATE]
    x = old["target"]
    eligibility = {cap: fine.preflight(prefix.path, x, len(prefix.frames), cap) for cap in CAPS}
    blank = bank.sim.scenes.FAMILIES[row["field"]].offset is None
    result = {
        "seed": row["seed"],
        "field": row["field"],
        "offset": row["offset"],
        "blank": blank,
        "target": x,
        "direct": movement(direct),
        "eligibility": eligibility,
        "trials": {},
    }
    if x is None:
        return result
    if blank:
        raise ValueError("Unexpected false landing in frozen bank")
    scene = tolerance.scene_for(row["seed"], row["field"])
    if tolerance.render_pair(row["seed"], row["field"], direct.ms, x) != old["optical"]:
        raise ValueError("Different optical truth at nominal arrival")
    for bias in OFFSETS:
        entry = {"baseline": score(row, direct.ms, effective(x, bias))}
        result["trials"][bias] = entry
        if eligibility[max(CAPS)] != "probe":
            continue
        sweep, decisions, observed = probe(scene, prefix, x, bias)
        entry.update(
            observed=observed,
            path=sweep.path[len(prefix.path) :],
            decisions={k: asdict(d) for k, d in decisions.items()},
            grades={},
        )
        for arm, step in {"unadjusted": 0, **{k: d.steps for k, d in decisions.items()}}.items():
            final = loaded(sweep, x + step)
            grades = {}
            for name, factor in RETURNS.items():
                delivered = effective(final.command, factor * bias)
                same_time = score(row, final.ms, effective(x, factor * bias))
                grades[name] = {"delivery": score(row, final.ms, delivered), "same_time": same_time}
            entry["grades"][arm] = {"motion": movement(final), "returns": grades}
    return result


def paired(group, reference="baseline"):
    """The direct baseline mixes any change in mechanics and the added time.
    Use same_epoch for the effect of command alone, or unadjusted to compare
    with a physical sweep that returns to the original target.
    """
    return {
        "n": len(group),
        "passed": sum(v["passed"] for v in group),
        "baseline": sum(v[reference] for v in group),
        "gains": sum(v["passed"] and not v[reference] for v in group),
        "losses": sum(v[reference] and not v["passed"] for v in group),
    }


def compare(rows, cap, metric, seat):
    """Report every stellar start, including direct fallbacks and refusals."""
    stars = [r for r in rows if not r["blank"]]
    outcomes = {}
    robust = {m: [] for m in (0, 5, 10)}
    for bias in OFFSETS:
        records, overhead = [], []
        for r in stars:
            trial = r["trials"].get(bias)
            original = trial["baseline"] if trial else None
            status = r["eligibility"][cap]
            final = same = waiting = original
            motion = r["direct"]
            if status == "probe":
                arm = trial["grades"][metric]
                motion = arm["motion"]
                final = arm["returns"][seat]["delivery"]
                same = arm["returns"][seat]["same_time"]
                waiting = trial["grades"]["unadjusted"]["returns"][seat]["delivery"]
                status = trial["decisions"][metric]["reason"]
                overhead.append(motion["elapsed_ms"] - r["direct"]["elapsed_ms"])
            if motion["exposures"] > cap:
                raise ValueError("Exposure cap violated")
            records.append(
                {
                    "seed": r["seed"],
                    "field": r["field"],
                    "offset": r["offset"],
                    "action": status,
                    "passed": bool(final and final["passed"]),
                    "baseline": bool(original and original["passed"]),
                    "same_epoch": bool(same and same["passed"]),
                    "unadjusted": bool(waiting and waiting["passed"]),
                    "area": None if not final else final["area"],
                    "motion": motion,
                }
            )
        for limit, group in robust.items():
            if abs(bias) <= limit:
                group.append(records)
        landed = [v for v in records if v["area"] is not None]
        outcomes[bias] = dict(
            **paired(records),
            deliveries=len(landed),
            same_epoch=sum(v["same_epoch"] for v in records),
            no_update=sum(v["unadjusted"] for v in records),
            vs_same_epoch=paired(records, "same_epoch"),
            vs_no_update=paired(records, "unadjusted"),
            actions=dict(Counter(v["action"] for v in records)),
            ms_per_probe=float(np.mean(overhead)) if overhead else None,
            worst_area=max(landed, key=lambda v: v["area"]) if landed else None,
            cost={
                k: {
                    "mean": float(np.mean([v["motion"][k] for v in records])),
                    "max": max(v["motion"][k] for v in records),
                }
                for k in ("exposures", "elapsed_ms", "travel", "reversals")
            },
            by={
                column: {
                    k: paired([r for r in records if r[column] == k])
                    for k in sorted({r[column] for r in records})
                }
                for column in ("seed", "field", "offset")
            },
        )
    robust_counts = {}
    for limit, groups in robust.items():
        complete = [
            {k: all(v[k] for v in item) for k in ("baseline", "passed", "unadjusted", "same_epoch")}
            for item in zip(*groups, strict=True)
        ]
        robust_counts[limit] = dict(
            **paired(complete),
            vs_same_epoch=paired(complete, "same_epoch"),
            vs_no_update=paired(complete, "unadjusted"),
        )
    return {"signed": outcomes, "all_sampled": robust_counts}


def run(directory, out):
    rows = read(directory)
    out.mkdir()
    sources = {
        Path(p).name: IO.sha(Path(p))
        for p in (__file__, fine.__file__, quality.__file__, tolerance.__file__, bank.__file__)
    }
    IO.dump(
        out / "protocol.json",
        {
            "caps": CAPS,
            "biases": OFFSETS,
            "returns": RETURNS,
            "archive": tolerance.STRICT_DATA,
            "sources": sources,
            "step": fine.STEP,
            "repeats": fine.REPEATS,
            "dev_only": True,
            "runtime_eligible": False,
        },
    )
    results = []
    with (out / "visits.jsonl").open("x") as stream:
        for i, row in enumerate(rows, 1):
            record = replay(row)
            results.append(record)
            print(json.dumps(record, separators=(",", ":"), allow_nan=False), file=stream, flush=True)
            if i % 24 == 0:
                print(i, "starts replayed", flush=True)
    summary = {
        str(cap): {
            metric: {seat: compare(results, cap, metric, seat) for seat in RETURNS} for metric in METRICS
        }
        for cap in CAPS
    }
    blanks = [r for r in results if r["blank"]]
    IO.dump(
        out / "summary.json",
        {
            "visits": IO.sha(out / "visits.jsonl"),
            "starts": len(rows),
            "blank_accepted": sum(r["target"] is not None for r in blanks),
            "blanks": len(blanks),
            "arms": summary,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("strict_results", type=Path)
    parser.add_argument("out", type=Path)
    opts = parser.parse_args()
    run(opts.strict_results, opts.out)
