"""Replay all fixed 17×50 conventional estimators on identical locked images."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import coarse_sweeps as scenes, profile_sweeps as profiles
from . import recovery_sweeps as experiment, traditional_focus as conventional


def _scans(measurements):
    scans = {}
    with (measurements / "stages.jsonl").open() as stream:
        for row in map(json.loads, stream):
            if row["stage"] != "coarse" or len(row["positions"]) != 17:
                continue
            start = row["positions"][8]
            if row["positions"] != conventional.grid(start, 17, 50):
                raise ValueError("Unexpected conventional grid")
            key = row["field"], row["seed"], start - profiles.START
            if key in scans:
                raise ValueError("Duplicate conventional grid")
            scans[key] = [
                dict(frame_id=meta["frame_id"], position=row["positions"][i // scenes.EXPOSURES],
                     hfr=data["hfr"], star_count=data["star_count"])
                for i, (meta, data) in enumerate(zip(row["exposures"], row["frames"], strict=True))
            ]
    return scans


def replay(start, frames, original):
    """The callback permits only the already acquired complete scan."""
    def measure(stage, positions):
        if stage != "coarse" or positions != conventional.grid(start, 17, 50):
            raise ValueError("Unexpected exposure request")
        return frames

    outputs = {}
    for name in conventional.MODES:
        result = conventional.run_conventional(start, measure, schedule="17x50", mode=name,
                                                exposure_cap=63, travel_cap=2100)
        previous = original[f"static_17x50_{name}"]
        if (result["frame_ids"] != previous["frame_ids"] or len(set(result["frame_ids"])) != 51
                or previous["frame_count"] != 51 or previous["positions"] != result["positions"]):
            raise ValueError("Conventional acquisitions do not match")
        outputs[name] = result
    return outputs


def same_grid_retry(primary, recovery):
    """Use the original result when available, else process the same images.

    Both fit attempts occur at the last station, before any return move.
    Only the selected final move is taken. No second scan, extra exposure,
    minimum-error lookup or model switch occurs.
    """
    keys = ("frame_ids", "positions", "frame_count")
    if any(primary[k] != recovery[k] for k in keys):
        raise ValueError("Retry requires the same exposures in the same order")
    selected = recovery if primary["best_position"] is None else primary
    route = conventional.route([primary["path"][0]], primary["positions"])
    target = selected["best_position"]
    route = conventional.route(route, [route[0] if target is None else target])
    if (route != selected["path"] or conventional.travel(route) != selected["travel"]
            or len(set(selected["frame_ids"])) != selected["frame_count"]
            or selected["frame_count"] != 51 or selected["travel"] > 2100):
        raise ValueError("Invalid retry path or exposure charge")
    return dict(selected, retry_used=primary["best_position"] is None)


def run(measurements, original, out):
    scans = _scans(measurements)
    locked = {}
    with (measurements / "sweeps.jsonl").open() as stream:
        for r in map(json.loads, stream):
            locked[r["field"], r["seed"], r["offset"]] = r["arms"]["17x50"]
    if not scans or scans.keys() != locked.keys():
        raise ValueError("Expected a complete locked 17-position comparison")
    rows = []
    with original.open() as stream:
        for r in map(json.loads, stream):
            key = r["field"], r["seed"], r["offset"]
            if key not in scans:
                continue
            start = profiles.START + r["offset"]
            results = replay(start, scans.pop(key), r["arms"])
            baseline = locked[key]
            if any(results["best_guarded"][k] != baseline[k] for k in
                   ("best_position", "frame_ids", "path", "reason", "travel")):
                raise ValueError("Guarded comparator changed from the locked sweep")
            retries = {mode: same_grid_retry(r["arms"][f"static_17x50_{mode}"], fit)
                       for mode, fit in results.items()}
            # Apply the same truth score to both sets only after all decisions.
            scores = {}
            for mode, fit in results.items():
                prior = r["arms"][f"static_17x50_{mode}"]
                scores["original_" + mode] = experiment._score(prior, r["p0_true"])
                scores["registered_" + mode] = experiment._score(fit, r["p0_true"])
                scores["retry_" + mode] = experiment._score(retries[mode], r["p0_true"])
            rows.append(dict(field=r["field"], seed=r["seed"], offset=r["offset"], arms=scores))
    if scans:
        raise ValueError("Missing original-width comparison")
    fields = sorted({r["field"] for r in rows})
    summary = dict(all=experiment._summary(rows),
                   by_field={f: experiment._summary([r for r in rows if r["field"] == f]) for f in fields},
                   sources={str(p): profiles.sha(p) for p in
                            (measurements/"stages.jsonl", measurements/"sweeps.jsonl", original,
                             Path(conventional.__file__), Path(__file__))})
    out.mkdir(parents=True, exist_ok=False)
    profiles.dump(out / "summary.json", summary)
    with (out / "paired.jsonl").open("x") as stream:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=stream)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    stats = run(args.measurements, args.original, args.output)
    for method, result in stats["all"].items():
        print(method, result["counts"], result["within_12p5"])


if __name__ == "__main__":
    main()
