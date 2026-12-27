"""Offline early stop on the ascending wide sweep, with no future tracking.

Only single-exposure Rust measurements can authorize an early decision.
The registered solution depends on the whole acquired stack and is kept
strictly behind the full 51-exposure fallback.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from itertools import islice
from pathlib import Path

import numpy as np

from . import profile_sweeps as profiles
from . import relative_focus
from . import traditional_focus as classic
from . import trajectory_approach as approach
from . import trajectory_focus as sim

STATIONS, STEP = 17, 50
AGREEMENT = STEP / 4
FULL = STATIONS * sim.EXPOSURES


def candidate(frames):
    """Require agreement of the width-minimum and two fits to this prefix."""
    medians = classic.station_medians(classic.station_columns(frames))
    if len(medians) < 6 or frames[-1]["position"] not in medians:
        return None
    x = min(medians, key=medians.get)
    minimum = medians[x]
    if (
        list(medians.values()).count(minimum) != 1
        or x - STEP not in medians
        or x + STEP not in medians
        or not all(
            any((k - x) * sign > 0 and y >= 1.25 * minimum for k, y in medians.items()) for sign in [-1, 1]
        )
    ):
        return None
    fit = classic.conventional_fit(frames, "hyperbola", min_confidence=0.90)
    if fit["best_position"] is None or abs(fit["optimum"] - x) > 30:
        return None
    robust = relative_focus.refit(frames, two_sided=True, regularized=True)
    if robust["best_position"] is None:
        return None
    p = robust["optimum"]
    if robust["r_squared"] < 0.90 or abs(p - x) > 30 or abs(fit["optimum"] - p) > AGREEMENT:
        return None
    flanks = min(sum((k - p) * direction > 0 for k in medians) for direction in (-1, 1))
    if flanks < 2:
        return None
    return dict(
        optimum=p,
        best_position=robust["best_position"],
        flanks=flanks,
        positions=len(medians),
        r_squared=robust["r_squared"],
        ordinary=fit["optimum"],
    )


def stable(previous, current):
    """Two consecutive prefixes with a well-supported interior minimum."""
    return (
        previous is not None
        and current is not None
        and current["flanks"] >= 3
        and current["positions"] >= 7
        and abs(current["optimum"] - previous["optimum"]) <= AGREEMENT
    )


def decide(start, observations):
    """Consume a forward-only iterator in groups of three. None requests the full policy."""
    if type(start) is not int or not 400 <= start <= 49600:
        raise ValueError("Invalid start for wide grid")
    stream = iter(observations)
    measured = []
    previous = None
    for station, x in enumerate(classic.grid(start, STATIONS, STEP), start=1):
        chunk = list(islice(stream, sim.EXPOSURES))
        if len(chunk) != sim.EXPOSURES or any(r["position"] != x for r in chunk):
            raise ValueError("Missing repeat or out-of-order scan")
        measured.extend(chunk)
        if station == STATIONS:
            return None
        current = candidate(measured)
        if stable(previous, current):
            return dict(
                previous=previous,
                current=current,
                station=station,
                frames=len(measured),
                position=current["best_position"],
            )
        previous = current


def replay(row, timing=sim.Timing()):
    """Reproduce the capture prefix and account for terminal approach and optical drift."""
    start = sim.profiles.START + row["offset"]
    stream = row["wide"]["raw_widths"]
    # Strip even the exposure identifiers: they encode time and applied position.
    decision = decide(start, ({k: r[k] for k in ("position", "hfr", "star_count")} for r in stream))
    return score_decision(row, decision, timing)


def score_decision(row, decision, timing):
    """Apply an already committed decision, keeping the complete receipt out of the policy."""
    original = row["arms"]["wide_regularized"]
    condition = sim.CONDITIONS[row["condition"]]
    start = sim.profiles.START + row["offset"]
    stream = row["wide"]["raw_widths"]
    load, sign = sim.directions(row["seed"])
    scene = sim.Scene(sim.scenes.FAMILIES[row["field"]], row["seed"], condition, sign)
    gap = condition.backlash_gap_steps
    captures = row["wide"]["captures"]
    full = approach.restore(original, captures, gap, timing)
    if (
        full.initial_load != load
        or full.start != start
        or len(stream) != FULL
        or [r["frame_id"] for r in stream] != full.frames
        or any(captures[r["frame_id"]]["commanded"] != r["position"] for r in stream)
    ):
        raise ValueError("Wide sequence mismatch")
    baseline = approach.replay(full, original, scene, approach.APPROACH)
    result = baseline
    if decision:
        h = sim.Timeline(start, timing, gap, load)
        for i, r in enumerate(stream[: decision["frames"]]):
            h.move(r["position"])
            event = h.exposure("coarse", i % sim.EXPOSURES)
            saved = captures[r["frame_id"]]
            if any(saved[k] != v for k, v in event.items()):
                raise ValueError("Early exposure differed from original")
            h.frames.append(r["frame_id"])
        if h.frames != full.frames[: len(h.frames)] or h.motion != full.motion[: len(h.motion)]:
            raise ValueError("Early path mismatch")
        record = dict(best_position=decision["position"], reason=None, frame_ids=h.frames)
        result = approach.replay(h, record, scene, approach.APPROACH)
        if result["travel"] > sim.TRAVEL_CAP or result["elapsed_ms"] >= baseline["elapsed_ms"]:
            raise ValueError("Invalid terminal cost")

    def score(shot):
        error = shot["physical_error"]
        return dict(
            status=shot["classification"],
            position=shot["best_position"],
            error=error,
            tight=error is not None and abs(error) <= 12.5,
            frames=shot["frame_count"],
            time_ms=shot["elapsed_ms"],
            travel=shot["travel"],
            reversals=shot["reversals"],
            shifted=shot["physical_restore_offset"] not in (None, 0),
        )

    return dict(
        seed=row["seed"],
        field=row["field"],
        offset=row["offset"],
        condition=row["condition"],
        decision=decision,
        full=score(baseline),
        early=score(result),
    )


def summary(rows):
    """Compare every start. Resample the entire seed to keep field and offset dependence."""
    blank = [r for r in rows if sim.scenes.FAMILIES[r["field"]].offset is None]
    stellar = [r for r in rows if sim.scenes.FAMILIES[r["field"]].offset is not None]
    if not stellar:
        raise ValueError("Missing stellar starts")

    def metrics(items, k):
        return dict(
            correct=sum(r[k]["status"] == "correct" for r in items),
            tight=sum(r[k]["tight"] for r in items),
            wrong=sum(r[k]["status"] == "wrong" for r in items),
            declined=sum(r[k]["status"] == "declined" for r in items),
            frames=sum(r[k]["frames"] for r in items),
            travel=sum(r[k]["travel"] for r in items),
            reversals=sum(r[k]["reversals"] for r in items),
            elapsed_ms=sum(r[k]["time_ms"] for r in items),
        )

    def totals(k):
        counts = metrics(stellar, k)
        return dict(
            counts,
            blanks=len(blank),
            false_blank=sum(r[k]["status"] == "false_starless" for r in blank),
            shifted=sum(r[k]["shifted"] for r in rows),
        )

    groups = defaultdict(list)
    for r in stellar:
        groups[r["seed"]].append(r)
    draws = np.random.default_rng(809).integers(len(groups), size=(10000, len(groups)))
    diffs = []
    for seed in sorted(groups):
        a = metrics(groups[seed], "full")
        b = metrics(groups[seed], "early")
        diffs.append({k: b[k] - a[k] for k in a})
    changes = {}
    for name in diffs[0]:
        delta = np.array([v[name] for v in diffs])
        changes[name] = dict(
            net=int(delta.sum()),
            per_seed=delta.tolist(),
            paired_95=np.quantile(delta[draws].sum(1), [0.025, 0.975]).tolist(),
        )
    return dict(
        stellar=len(stellar),
        stops=sum(r["decision"] is not None for r in stellar),
        full=totals("full"),
        early=totals("early"),
        changes=changes,
        gained=sum(r["full"]["status"] != "correct" and r["early"]["status"] == "correct" for r in stellar),
        lost=sum(r["full"]["status"] == "correct" and r["early"]["status"] != "correct" for r in stellar),
    )


def run(verified, output):
    """Read only shards covered by the completed terminal-approach experiment."""
    raw = json.loads(verified.read_bytes())
    if (
        raw["source"] != profiles.sha(Path(approach.__file__))
        or raw["dev_only"] is not True
        or raw["runtime_eligible"] is not False
        or raw["chosen"] != approach.APPROACH
        or raw["scores"] != profiles.sha(verified.with_name("approaches.jsonl"))
    ):
        raise ValueError("Unverified reference study")
    rows = defaultdict(list)
    seen = set()
    for name, digest in sorted(raw["inputs"].items()):
        path = Path(name)
        if profiles.sha(path) != digest:
            raise ValueError("Changed trajectory input")
        if path.name == "protocol.json":
            for source, v in json.loads(path.read_bytes())["sources"].items():
                if profiles.sha(Path(source)) != v:
                    raise ValueError("Changed trajectory code")
        elif path.name == "sweeps.jsonl":
            with path.open() as stream:
                for line in stream:
                    r = replay(json.loads(line))
                    key = (r["condition"], r["seed"], r["field"], r["offset"])
                    if key in seen:
                        raise ValueError("Duplicate start")
                    seen.add(key)
                    rows[r["condition"]].append(r)
    if len(seen) != raw["starts"] or set(rows) != set(sim.CONDITIONS):
        raise ValueError("Missing starts")
    tables = {k: summary(v) for k, v in rows.items()}
    for k, table in tables.items():
        baseline = raw["results"][k]["wide_regularized"][str(approach.APPROACH)]
        if any(
            table["full"][j] != baseline[j] for j in ("correct", "wrong", "declined", "tight", "false_blank")
        ):
            raise ValueError("Full solution did not reproduce")
    t = tables["all"]
    a, b = t["early"], t["full"]
    efficient = (
        10 * a["frames"] <= 9 * b["frames"]
        and a["correct"] >= b["correct"]
        and a["wrong"] <= b["wrong"]
        and a["false_blank"] == 0
    )
    output.mkdir(parents=True, exist_ok=False)
    path = output / "decisions.jsonl"
    with path.open("x") as stream:
        for condition in sorted(rows):
            for r in rows[condition]:
                print(json.dumps(r, allow_nan=False, separators=(",", ":")), file=stream)
    profiles.dump(
        output / "summary.json",
        dict(
            dev_only=True,
            runtime_eligible=False,
            source=profiles.sha(Path(__file__)),
            baseline=profiles.sha(verified),
            decisions=profiles.sha(path),
            results=tables,
            efficient_in_combined=efficient,
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("verified", type=Path, help="Completed trajectory_approach summary.json")
    cli.add_argument("--output", type=Path, required=True)
    run(**vars(cli.parse_args()))
