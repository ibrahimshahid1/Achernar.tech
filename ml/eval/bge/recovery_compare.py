"""Compare paired offline acquisitions and audit an original-first retry.

A successful original result always stands. On failure start at its actual
returned position with its entire cost debited. Reanalyze any identical
frames already in memory. A new station is charged before permitting its
widths to affect a decision. No truth or post-hoc accuracy enters the rule.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import coarse_sweeps as scenes, profile_sweeps as profiles
from . import recovery_sweeps as experiment, traditional_focus as conventional


def _check(row, start, frames, travel):
    path, ids = row["path"], row["frame_ids"]
    target = start if row["best_position"] is None else row["best_position"]
    if (not path or path[0] != start or path[-1] != target
            or any(not 0 <= x <= 50000 for x in path)
            or any(abs(x - y) > 500 for x, y in zip(path, path[1:]))
            or conventional.travel(path) != row["travel"] or row["travel"] > travel
            or len(ids) != len(set(ids)) or len(ids) != row["frame_count"] or len(ids) > frames):
        raise ValueError("Invalid movement or exposure receipt")


def hybrid(start, primary, alternative, *, frame_cap=63, travel_cap=2100):
    """Replay the recorded causal sequence, stopping at the first unaffordable grid.

    The alternative already ran independently. Its observations and next
    requests are identical up to the point where a budget denial occurs.
    Even a failed primary's return to start is counted. Reused image keys
    include the stage, so a repeated coordinate in a new stage is charged.
    """
    _check(primary, start, frame_cap, travel_cap)
    ids = list(primary["frame_ids"])
    path = list(primary["path"])
    entered = []

    def report(best, reason, route):
        result = dict(best_position=best, reason=reason, path=route, travel=conventional.travel(route),
                      frame_count=len(ids), frame_ids=ids, secondary_stages=entered,
                      used_primary=primary["best_position"] is not None)
        _check(result, start, frame_cap, travel_cap)
        return result

    if primary["best_position"] is not None:
        return report(primary["best_position"], None, path)

    attempted = set()
    for stage in alternative["requests"]:
        count, keys = scenes.EXPOSURES, stage["frame_ids"]
        if len(keys) != count * len(stage["positions"]) or len(set(keys)) != len(keys):
            raise ValueError("Incomplete or repeated frame IDs")
        if not attempted.isdisjoint(keys):
            raise ValueError("Reused exposure across different recovery stages")
        attempted.update(keys)
        visit, fresh = [], []
        for i, x in enumerate(stage["positions"]):
            missing = [key for key in keys[count*i:count*(i+1)] if key not in ids]
            if missing:
                visit.append(x)
                fresh.extend(missing)
        if stage["stage"] == "coarse" and fresh:
            raise ValueError("Initial sweep differs from the original acquisition")
        proposed = conventional.route(path, visit)
        reserve = conventional.route(proposed, [start])
        if len(ids) + len(fresh) > frame_cap or conventional.travel(reserve) > travel_cap:
            return report(None, "budget_preflight", conventional.route(path, [start]))
        entered.append(dict(stage=stage["stage"], reused=len(keys)-len(fresh), new=len(fresh)))
        path = proposed
        ids.extend(fresh)
    best = alternative["best_position"]
    final = conventional.route(path, [start if best is None else best])
    if conventional.travel(final) > travel_cap:
        return report(None, "final_travel_budget", conventional.route(path, [start]))
    return report(best, alternative["reason"], final)


def _key(r):
    return r["field"], r["seed"], r["offset"]


def _prior_rows(path):
    # The phase and target information in the original scoring file is never
    # passed to hybrid(). Use the complete set of original acquisitions.
    out = {}
    with path.open() as stream:
        for row in map(json.loads, stream):
            arms = row["arms"]
            original = arms.get("staged_sparse_63", arms.get("sparse_recovery"))
            if _key(row) in out or not original:
                raise ValueError("Missing or ambiguous primary result")
            out[_key(row)] = original, arms["static_17x50_best_guarded"]
    return out


def _receipt(result):
    return {k: result[k] for k in ("best_position", "reason", "path", "travel", "frame_ids", "frame_count")}


def compare(rows, prior):
    for row in rows:
        original, fixed = prior[_key(row)]
        baseline = _receipt(original)
        arms = row["arms"]
        start = row["start_position"]
        alternative = arms["staged"]
        if arms["17x50"]["frame_ids"] != fixed["frame_ids"]:
            raise ValueError("Different fixed-grid exposure streams")
        if alternative["requests"][0]["frame_ids"] != baseline["frame_ids"][:21]:
            raise ValueError("Different initial exposure streams")
        compared = dict(primary=baseline, recovered=_receipt(arms["staged_63"]),
                        original_17=_receipt(fixed), recovered_17=_receipt(arms["17x50"]),
                        hybrid=hybrid(start, baseline, alternative))
        for outcome in compared.values():
            _check(outcome, start, 63, 2100)
        # Truth enters only after all decisions, including the hybrid.
        scores = {k: experiment._score(value, row["p0_true"]) for k, value in compared.items()}
        yield dict(field=row["field"], seed=row["seed"], offset=row["offset"], arms=scores)


def audit_groups(path, hashes, required=()):
    """Score track locations after collection. Never filter a decision by truth."""
    groups = Counter(starless_tracks=0, off_source_tracks=0, starless_widths=0, tracks=0)
    frame_counts = Counter()
    all_hashes = {}
    with path.open() as stream:
        for row in map(json.loads, stream):
            field = scenes.FAMILIES[row["field"]]
            missing = field.offset is None
            centers = scenes.case_layout(field, row["seed"])[1]
            groups["groups"] += 1
            groups["rejected_candidates"] += sum(row["rejected"].values())
            groups["starless_groups"] += int(missing)
            for track in row["tracks"]:
                groups["tracks"] += 1
                if missing:
                    groups["starless_tracks"] += 1
                elif np.min(np.linalg.norm(centers - [track["x"], track["y"]], axis=1)) > 3.:
                    groups["off_source_tracks"] += 1
            for image, measured in zip(row["exposures"], row["frames"], strict=True):
                identifier, digest = image["frame_id"], image["hashes"]
                if all_hashes.setdefault(identifier, digest) != digest:
                    raise ValueError("Same exposure ID with different pixels")
                if identifier in hashes and hashes[identifier] != digest:
                    raise ValueError("Exposure hash differs from original")
                frame_counts[measured["reason"] or "valid"] += 1
                if missing and measured["hfr"] is not None:
                    groups["starless_widths"] += 1
    if not set(required) <= all_hashes.keys() & hashes.keys():
        raise ValueError("Incomplete paired hashes for initial or fixed-grid exposures")
    return dict(groups=groups, frame_uses=frame_counts, unique_frames=len(all_hashes),
                exact_archived_frames=len(all_hashes.keys() & hashes.keys()))


def run(measurements, original, frame_cache, output):
    prior = _prior_rows(original)
    hashes = {}
    for path in frame_cache:
        with path.open() as stream:
            for row in map(json.loads, stream):
                if hashes.setdefault(row["frame_id"], row["hashes"]) != row["hashes"]:
                    raise ValueError("Inconsistent frame receipts")
    output.mkdir(parents=True, exist_ok=False)
    measured = measurements / "sweeps.jsonl"
    stages = measurements / "stages.jsonl"
    with measured.open() as stream:
        rows = list(compare(map(json.loads, stream), prior))
    fields = sorted({r["field"] for r in rows})
    required = {key for r in rows for key in r["arms"]["original_17"]["frame_ids"]}
    required.update(key for r in rows for key in r["arms"]["primary"]["frame_ids"][:21])
    audit = audit_groups(stages, hashes, required)
    report = dict(all=experiment._summary(rows), audit=audit,
                  by_field={f: experiment._summary([r for r in rows if r["field"] == f]) for f in fields},
                  sources={str(p): profiles.sha(p) for p in
                           [measured, stages, original, *frame_cache, Path(__file__)]})
    profiles.dump(output / "summary.json", report)
    with (output / "paired.jsonl").open("x") as stream:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=stream)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--measurements", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True, help="Original paired-sweeps.jsonl")
    parser.add_argument("--frame-cache", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    report = run(**vars(parser.parse_args()))
    for arm, stats in report["all"].items():
        print(arm, stats["counts"], stats["costs"]["frames_total"], stats["costs"]["travel_total"])


if __name__ == "__main__":
    main()
