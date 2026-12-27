"""Offline, paired replay of terminal approaches for trajectory_focus.

No image is acquired or refitted here. The replay validates the original
motion and capture timeline, then changes only motion after acquisition.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np

from . import traditional_focus as classic
from . import trajectory_focus as sim
from .profile_sweeps import dump, sha

ARMS = ("wide_original", "wide_retry", "wide_symmetric", "wide_regularized", "staged_original", "staged_retry")
APPROACH = 25
MARGINS = (10, APPROACH, 50)


def plan(path, request, load, margin=APPROACH):
    """Plan with commands alone. Positive loading defines the reference axis.

    No simulated backlash, applied positions or optical truth enter the
    decision. A refusal tries to restore the initial direction of loading.
    """
    if (
        not path
        or not all(type(x) is int and 0 <= x <= 50000 for x in path)
        or any(abs(a - b) > 500 for a, b in zip(path, path[1:]))
        or type(load) is not int
        or load not in (-1, 1)
        or type(margin) is not int
        or not 0 < margin <= 500
        or (request is not None and (type(request) is not int or not 0 <= request <= 50000))
    ):
        raise ValueError("Invalid terminal motion request")
    home = path[0]
    fallback = classic.route(path, [home])
    if classic.travel(fallback) > sim.TRAVEL_CAP:
        raise ValueError("No return reserved")

    def preload(target, direction):
        via = target - direction * margin
        if not 0 <= via <= 50000:
            return None
        stops = [target] if direction * (target - path[-1]) >= margin else [via, target]
        moves = classic.route(path, stops)
        return moves if classic.travel(moves) <= sim.TRAVEL_CAP else None

    if request is not None:
        route = preload(request, 1)
        if route is not None:
            return route, request, "approach"
    route = preload(home, load)
    if route is None:
        return fallback, None, "direct_return"
    return route, None, "loaded_return"


def restore(record, captures, gap, timing):
    """Reconstruct the motion and exposure prefix independently of final scoring."""
    history = sim.Timeline(record["path"][0], timing, gap, record["initial_load"])
    ids = record["frame_ids"]
    count = record["n_scan_moves"]
    if (
        len(ids) != record["frame_count"]
        or len(set(ids)) != len(ids)
        or not 0 < len(ids) <= sim.FRAME_CAP
        or not 0 <= count <= len(record["motion"])
    ):
        raise ValueError("Malformed acquisition prefix")
    # A command may finish exactly as the first exposure starts. Sort by
    # completion time to distinguish that event from the preceding move.
    trace = [(m["completed_ms"], None, m) for m in record["motion"][:count]]
    trace.extend((captures[k]["readout_end_ms"], k, captures[k]) for k in ids)
    for _, ident, entry in sorted(trace, key=lambda item: item[0]):
        if ident is None:
            history.move(entry["commanded"])
            if not history.motion or history.motion[-1] != entry:
                raise ValueError("Unreproducible move")
        else:
            event = history.exposure(entry["stage"], entry["repeat"])
            if any(entry[k] != v for k, v in event.items()) or (
                entry["commanded"],
                entry["applied"],
                entry["direction"],
            ) != (history.command, history.applied, history.direction):
                raise ValueError("Unreproducible exposure")
            history.frames.append(ident)
    if (
        history.frames != ids
        or history.path != record["path"][: count + 1]
        or history.command != record["scan_command"]
        or history.ms != record["scan_ms"]
        or history.applied != record["scan_applied"]
    ):
        raise ValueError("Chronology changed")
    return history


def replay(history, record, scene, margin):
    """Recompute drift at the new landing time while preserving the fit."""
    route, best, how = plan(history.path, record["best_position"], history.initial_load, margin)
    path = history.fork()
    for step in route[len(path.path) : -1]:
        path.move(step)
    reason = record["reason"] if best == record["best_position"] else "approach_unavailable"
    result = sim.landed(path, best, reason, scene)
    if (
        result["path"] != route
        or result["best_position"] != best
        or result["frame_ids"] != record["frame_ids"]
        or result["travel"] > sim.TRAVEL_CAP
    ):
        raise ValueError("Terminal route or capture mismatch")
    return dict(result, action=how)


def rescore(row, timing):
    field = sim.scenes.FAMILIES[row["field"]]
    condition = sim.CONDITIONS[row["condition"]]
    load, sign = sim.directions(row["seed"])
    scene = sim.Scene(field, row["seed"], condition, sign)
    if set(row["arms"]) != set(ARMS):
        raise ValueError("Incomplete strategies")
    wide = row["arms"]["wide_original"]["frame_ids"]
    if set(wide) != set(row["wide"]["captures"]) or set(row["arms"]["staged_retry"]["frame_ids"]) != set(
        row["staged"]["captures"]
    ):
        raise ValueError("Unaccounted exposure")
    for k, record in row["arms"].items():
        fixed = k.startswith("wide")
        if (
            record["initial_load"] != load
            or record["path"][0] != sim.profiles.START + row["offset"]
            or (fixed and (record["frame_ids"] != wide or len(wide) != 51))
        ):
            raise ValueError("Starting state or exposure stream changed")
        captures = row["wide" if fixed else "staged"]["captures"]
        h = restore(record, captures, condition.backlash_gap_steps, timing)
        if sim.landed(h.fork(), record["best_position"], record["reason"], scene) != record:
            raise ValueError("Unreproducible direct landing")
        for margin in (0, *MARGINS):
            shot = replay(h, record, scene, margin) if margin else record
            yield dict(
                seed=row["seed"],
                field=field.name,
                condition=row["condition"],
                offset=row["offset"],
                arm=k,
                margin=margin,
                action=shot.get("action", "direct"),
                status=shot["classification"],
                command_status=shot["commanded_classification"],
                error=shot["physical_error"],
                command_error=shot["commanded_error"],
                travel=shot["travel"],
                frames=shot["frame_count"],
                elapsed_ms=shot["elapsed_ms"],
                reversals=shot["reversals"],
                slack=shot["terminal_slack"],
                restore=shot["physical_restore_offset"],
                lost_landing=record["best_position"] is not None and shot["best_position"] is None,
            )


def tabulate(rows):
    groups = defaultdict(list)
    for r in rows:
        key = (r["condition"], r["arm"], str(r["margin"]))
        groups[key].append(r)
    result = defaultdict(lambda: defaultdict(dict))
    for (condition, arm, margin), all_rows in groups.items():
        stellar = [r for r in all_rows if sim.scenes.FAMILIES[r["field"]].offset is not None]
        if not stellar:
            raise ValueError("No stellar outcomes")
        outcomes = Counter(r["status"] for r in all_rows)
        landed = [abs(r["error"]) for r in stellar if r["error"] is not None]
        result[condition][arm][margin] = dict(
            stellar=len(stellar),
            blanks=len(all_rows) - len(stellar),
            false_blank=outcomes["false_starless"],
            correct=outcomes["correct"],
            tight=sum(e <= 12.5 for e in landed),
            wrong=outcomes["wrong"],
            declined=sum(r["status"] == "declined" for r in stellar),
            command_correct=sum(r["command_status"] == "correct" for r in stellar),
            command_overstates=sum(
                r["command_status"] == "correct" and r["status"] == "wrong" for r in stellar
            ),
            shifted_returns=sum(r["restore"] not in (None, 0) for r in all_rows),
            all_returns=sum(r["restore"] is not None for r in all_rows),
            lost=sum(r["lost_landing"] for r in stellar),
            median_error=float(np.median(landed)) if landed else None,
            costs={
                k: float(np.mean([r[k] for r in stellar]))
                for k in ("frames", "travel", "elapsed_ms", "reversals")
            },
        )
    return result


def intervals(rows):
    """Paired seed-block bootstrap of correct, wrong and tight landing counts."""
    values = defaultdict(lambda: np.zeros((len(sim.SEEDS), 3), dtype=int))
    for r in rows:
        if sim.scenes.FAMILIES[r["field"]].offset is None:
            continue
        err = r["error"]
        values[r["condition"], r["arm"], r["margin"]][sim.SEEDS.index(r["seed"])] += np.array(
            [r["status"] == "correct", r["status"] == "wrong", err is not None and abs(err) <= 12.5]
        )
    index = np.random.default_rng(803).integers(len(sim.SEEDS), size=(10000, len(sim.SEEDS)))
    comparisons = {}
    for condition in sim.CONDITIONS:
        candidate = values[condition, "wide_regularized", APPROACH]
        comparisons[condition] = {}
        for arm in ARMS:
            for distance in (0, APPROACH):
                delta = candidate - values[condition, arm, distance]
                lo, hi = np.quantile(delta[index].sum(axis=1), [0.025, 0.975], axis=0)
                comparisons[condition][f"{arm}_{distance}"] = dict(
                    change=delta.sum(axis=0).tolist(),
                    lower=lo.tolist(),
                    upper=hi.tolist(),
                    by_seed=delta.tolist(),
                )
    return comparisons


def run(folders, output):
    """Use a complete aligned design. Do not silently drop a failed or duplicate sweep."""
    rows = []
    paths = {}
    seen = set()
    sources = None
    expected = {
        (seed, field, offset, condition)
        for seed, field, offset, condition in product(
            sim.SEEDS, sim.scenes.FAMILIES, sim.DEFAULT_OFFSETS, sim.CONDITIONS
        )
    }
    for folder in folders:
        protocol = folder / "protocol.json"
        raw = folder / "sweeps.jsonl"
        info = json.loads(protocol.read_bytes())
        if (
            info.get("dev_only") is not True
            or info["timing"] != asdict(sim.Timing())
            or info["frames"] != sim.FRAME_CAP
            or info["travel_steps"] != sim.TRAVEL_CAP
            or info["seed_bank"] != list(sim.SEEDS)
            or {c: asdict(sim.CONDITIONS[c]) for c in info["conditions"]} != info["conditions"]
        ):
            raise ValueError("Unsupported trajectory design")
        if sources is None:
            sources = info["sources"]
            required = {Path(sim.__file__).resolve(), Path(classic.__file__).resolve()}
            if not required.issubset({Path(p).resolve() for p in sources}) or any(
                sha(Path(p)) != v for p, v in sources.items()
            ):
                raise ValueError("Unverified trajectory source")
        if sources != info["sources"]:
            raise ValueError("Mixed implementations")
        roster = set(product(info["shard_seeds"], info["fields"], info["offsets"], info["conditions"]))
        paths[str(protocol)] = sha(protocol)
        paths[str(raw)] = sha(raw)
        with raw.open() as stream:
            for line in stream:
                row = json.loads(line)
                key = (row["seed"], row["field"], row["offset"], row["condition"])
                if key not in roster or key in seen or key not in expected:
                    raise ValueError("Unexpected or duplicate start")
                seen.add(key)
                roster.remove(key)
                rows.extend(rescore(row, sim.Timing()))
        if roster or sha(raw) != paths[str(raw)]:
            raise ValueError("Incomplete or changing shard")
    if seen != expected:
        raise ValueError("Incomplete study")
    results = tabulate(rows)
    paired = intervals(rows)
    output.mkdir(parents=True, exist_ok=False)
    full = output / "approaches.jsonl"
    with full.open("x") as f:
        for r in rows:
            print(json.dumps(r, allow_nan=False, separators=(",", ":")), file=f)
    dump(
        output / "summary.json",
        dict(
            dev_only=True,
            runtime_eligible=False,
            inputs=paths,
            source=sha(Path(__file__)),
            starts=len(seen),
            rows=len(rows),
            scores=sha(full),
            margins=MARGINS,
            chosen=APPROACH,
            results=results,
            comparison="Wide regularized, increasing 25-step approach minus named arm and margin. "
            "Counts in order: correct, wrong, within 12.5. Clustered by seed.",
            paired=paired,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    run(**vars(parser.parse_args()))
