"""Evaluate offline sky-report eligibility with one unknown truth per camera frame.

The visibility mask stays fixed. Partial labels are consumed only *after*
applying the outer-fold rules. Whole-camera bad-report bounds include every
joint completion of each image, including occasions with no visible sky.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_area_bounds as area, coc_camera_bounds as camera
from ml.eval import coc_obstruction_screen as obs, coc_reporting_bounds as bad
from ml.eval import coc_reviewed_sky as guarded
from ml.eval import coc_risk_inputs as inputs, coc_sensor_texture as texture
from ml.eval import coc_sky_replay as replay, coc_sky_report as sky
from ml.train import coc_folds as folds

POLICIES = ("screen", "margin", "rgb", "appearance", "eligible_only", "routed_current", "repeat_veto")


def index(rows):
    result = {(r["seed"], r["name"]): r for r in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate exposure")
    return result


def controls(runs, history, screen):
    refs = {}
    for seed in folds.SEEDS:
        counts, digest = obs.load_area(runs, seed)
        source = inputs.single_run(runs, seed, None)
        if (digest != screen["inputs"][f"area-{seed}.json"]
                or sha256_file(source) != screen["inputs"][source.name]):
            raise ValueError("Camera study input changed")
        for group in json.loads(source.read_bytes())["groups"]:
            fold = group["fold"]
            if fold is None:
                continue
            if history["trials"][f"{seed}-{fold}"] != group["reference"]:
                raise ValueError("Different cloud model")
            for row in group["frames"]:
                name = row["name"]
                if (seed, name) in refs or row["group"] != counts[name]["group"]:
                    raise ValueError("Duplicate or misassigned image")
                refs[seed, name] = (fold, row, counts[name]["area"])
    return refs


def apply(row, flag, spec):
    """Compute eligible estimates without using reference classes or coverage."""
    v = row["camera"]
    if row["report"] != sky.report(v):
        raise ValueError("Different shadow policy")
    if v is None or 10*v["blocked"] > 3*v["support"]:
        if flag["scores"] is not None:
            raise ValueError("Scored an unsupported or already blocked camera")
        return []
    scores = flag["scores"]
    if (not scores or scores.keys() != spec["cuts"].keys()
            or not all(0 <= x <= 1 for x in scores.values())
            or set(flag["flagged"]) != {k for k, x in scores.items() if x > spec["cuts"][k]}
            or not np.isclose(scores["fraction"], v["blocked"]/v["support"], atol=1.e-7, rtol=0)):
        raise ValueError("Changed obstruction policy or mask")
    kept = []
    for policy in POLICIES:
        if policy == "repeat_veto" and row["history"] in guarded.REPEATS:
            continue
        model = "persistence" if policy in ("screen", "repeat_veto") else policy
        review = model in flag["flagged"] if policy != "margin" else False
        if sky.report(v, review=review)["estimate"] is not None:
            kept.append(policy)
    return kept


def join(runs, history, screen):
    for study in (history, screen):
        if (study["dev_only"] is not True or study["runtime_eligible"] is not False
                or study["final_test_used"] is not False):
            raise ValueError("Use public development data only")
    for src in (sky, replay, sky.evidence, obs, texture):
        p = Path(src.__file__)
        if (screen["code"][p.name] != sha256_file(p)
                or (src in (sky, replay, sky.evidence) and history["versions"][p.name] != sha256_file(p))):
            raise ValueError("Model-routing or screen implementation changed")
    refs = controls(runs, history, screen)
    traces, decisions = index(history["frames"]), index(screen["rows"])
    if traces.keys() != decisions.keys() or traces.keys() != refs.keys() or len(refs) != 645*len(folds.SEEDS):
        raise ValueError("Incomplete development data")
    specs = {(r["seed"], r["fold"]): r for r in screen["fits"]}
    if len(screen["fits"]) != len(specs) or len(specs) != folds.FOLDS*len(folds.SEEDS):
        raise ValueError("Incomplete set of outer fits")
    rows = []
    for key, r in traces.items():
        f = decisions[key]
        seed, name = key
        fold, ref, truth = refs[key]
        if (r["fold"] != f["fold"] or f["fold"] != fold
                or r["group"] != f["group"] or f["group"] != ref["group"]):
            raise ValueError("Mismatched episode or fold")
        kept = apply(r, f, specs[seed, fold])
        v = r["camera"]
        base = ref["camera"]
        if (v is None) != (truth is None) or (v is None) != (base is None):
            raise ValueError("Mismatched coverage")
        gate = "missing"
        triplet = None
        if v is not None:
            if (v["support"]*16 != truth["support"] or v["support"] != base["support"]
                    or v["blocked"] != base["blocked"] or v["visible"] != v["support"]-v["blocked"]
                    or screen["features"][name]["status"] != r["history"]):
                raise ValueError("Different camera or history")
            gate = area.bounds(truth["counts"], truth["support"])["gate"]
            if v["visible"]:
                score = guarded.decision(v, screen["features"][name], r["history"], specs[seed, fold])
                if ((score["screen"] is None) != (f["scores"] is None)
                        or (score["estimate"] is not None) != ("repeat_veto" in kept)):
                    raise ValueError("Independent report did not replay")
                if f["scores"] is not None and (
                        abs(score["screen"]["score"] - f["scores"]["persistence"]) > 1.e-6
                        or score["screen"]["review"] != ("persistence" in f["flagged"])):
                    raise ValueError("Different out-of-fold review score")
                triplet = camera.counts(dict(current=v["current_cloud"], temporal=v["cloud"],
                                             visible=v["visible"], support=v["support"]))
                if r["history"] != "paired" and triplet[0] != triplet[1]:
                    raise ValueError("Fallback changed the single-frame estimate")
        if gate != f["gate"]:
            raise ValueError("Different producer labels")
        rows.append(dict(seed=seed, name=name, group=r["group"], gate=gate,
                         counts=truth["counts"] if truth else None,
                         support=truth["support"] if truth else None,
                         camera=triplet, history=r["history"], kept=kept))
    return rows


def summarize(rows):
    """The historical bad-report rule is >30% blocked OR >25 pp cloud error."""
    groups = defaultdict(list)
    for row in rows:
        if row["kept"]:
            groups[row["name"]].append(row)
    reports = []
    for group in groups.values():
        first = group[0]
        if any((r["support"], r["counts"], r["group"]) !=
               (first["support"], first["counts"], first["group"]) for r in group):
            raise ValueError("Different truth on the same exposure")
        possible = bad.outcomes(first["counts"], first["support"],
                                [(r["camera"][1], r["camera"][2]) for r in group])
        reports.append((possible, [r["kept"] for r in group]))
    bounds = bad.score(reports, POLICIES)
    for k in POLICIES:
        kept = [r for r in rows if k in r["kept"]]
        high = {r["name"] for r in kept if r["gate"] == "high"}
        bounds[k].update(images=len({r["name"] for r in kept}), high_images=len(high),
                         high_episodes=len({r["group"] for r in kept if r["gate"] == "high"}),
                         gates=dict(Counter(r["gate"] for r in kept)),
                         temporal=sum(r["history"] == "paired" for r in kept))
    comparisons = {}
    for key in ("available", "margin", "screen", "repeat_veto"):
        pool = [r for r in rows if (r["camera"] if key == "available" else key in r["kept"])]
        # Some images have no known sky or cloud. Their possible absence of
        # sky is included in bad-report counts and excluded only from MAE.
        known = [r for r in pool if r["counts"][0]+r["counts"][1] > 0]
        result = camera.interval_summary(known)
        if result is not None:
            result["unknown_visible"] = len(pool)-len(known)
            result["priority"] = camera.priorities(result, 2.0)
        comparisons[key] = result
    return dict(reports=bounds, mae_change=comparisons, gates=dict(Counter(r["gate"] for r in rows)))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("runs", "replay", "screen", "out"):
        cli.add_argument("--"+name, type=Path, required=True)
    args = cli.parse_args()
    digests = {k: sha256_file(p) for k, p in (("replay", args.replay), ("screen", args.screen))}
    rows = join(args.runs, json.loads(args.replay.read_bytes()), json.loads(args.screen.read_bytes()))
    summary = summarize(rows)
    result = dict(dev_only=True, runtime_eligible=False, final_test_used=False,
                  study="Camera error for guarded minus current on the same reported exposures, pp",
                  bad="Obstruction above 30 percent or absolute cloud error above 25 pp",
                  source=sha256_file(Path(__file__)), route=sha256_file(Path(guarded.__file__)),
                  inputs=digests, **summary, rows=rows)
    with args.out.open("x") as out:
        json.dump(result, out, allow_nan=False, separators=(",", ":"))
        out.write("\n")


if __name__ == "__main__":
    main()
