"""Exploratory warning-preserving release rules on public, cross-fitted evidence.

The three-way veto was motivated by inspecting development failures. These
results describe that development set, including the cost of extra refusals.
No independent release test, new training target or model selection occurs.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_camera_bounds as camera, coc_obstruction_screen as obs
from ml.eval import coc_release_audit as audit, coc_reporting_bounds as bad
from ml.eval import coc_reviewed_sky as guarded, coc_risk as risk, coc_risk_inputs as inputs
from ml.eval import coc_sensor_texture as texture
from ml.train import coc_folds as folds, coc_nested as nested

SOURCES = ("rgb", "eligible_only", "persistence")
BUDGETS = (5, 10, 15, 20)
SINGLES = ("fraction", "rgb", "appearance", "eligible_only", "persistence", "routed_current")
MATCHED = tuple("matched_"+k for k in SINGLES)
POLICIES = ("screen", "margin_repeat", *SINGLES, "rgb_eligible", "all_scores",
            *(f"veto_{b}" for b in BUDGETS if b != 10), *MATCHED)


def training_scores(runs, screen, seed, outer, spec, held_out):
    """Reconstruct cutoffs from inner data excluding the outer episode set."""
    rows = []
    for inner in range(folds.FOLDS):
        if inner == outer:
            continue
        pair = nested.PAIRS.index(tuple(sorted((inner, outer))))
        src = inputs.single_run(runs, seed, pair)
        if sha256_file(src) != screen["inputs"][src.name]:
            raise ValueError("Changed nested inputs")
        parts = [p for p in json.loads(src.read_bytes())["groups"] if p["fold"] == inner]
        if len(parts) != 1:
            raise ValueError("Unexpected inner split")
        for r in parts[0]["frames"]:
            if r["group"] in held_out:
                raise ValueError("Outer episode in the threshold fit")
            x = obs.as_features(r["camera"])
            if x is not None:
                rows.append(dict(name=r["name"], x=x))
    if len({r["name"] for r in rows}) != len(rows):
        raise ValueError("Duplicate training exposure")
    x, live = texture.matrix(rows, screen["features"])
    models = spec["fits"]
    fallback = obs.predict(x["appearance"], models["appearance"]["model"])
    cuts = {b: {} for b in BUDGETS}
    for key in SOURCES:
        score = obs.predict(x[key], models[key]["model"]) if models[key] else fallback.copy()
        if key == "persistence":
            score[~live] = fallback[~live]
        for budget in BUDGETS:
            cuts[budget][key] = risk.threshold(score, budget)
        if not np.isclose(cuts[10][key], spec["cuts"][key], atol=1.e-9, rtol=0):
            raise ValueError("Failed to reproduce training cutoff")
    return cuts


def accept(scores, cuts, held):
    """Apply fold-specific cutoffs to a frame passing margin and repeat checks."""
    if held:
        return []
    flagged = set(scores["flagged"])
    answer = ["margin_repeat", *(key for key in SINGLES if key not in flagged)]
    if not flagged.intersection(("rgb", "eligible_only")):
        answer.append("rgb_eligible")
    if not flagged:
        answer.append("all_scores")
    for budget in BUDGETS:
        if all(scores["scores"][k] <= cuts[budget][k] for k in SOURCES):
            answer.append("screen" if budget == 10 else f"veto_{budget}")
    if ("screen" in answer) != (not flagged.intersection(SOURCES)):
        raise ValueError("Veto disagrees with source screens")
    return answer


def match_cost(rows, scores):
    """Match the number withheld in each seed and outer fold, never online."""
    eligible = [r for r in rows if "margin_repeat" in r["admit"]]
    count = sum("screen" not in r["admit"] for r in eligible)
    names = [r["name"] for r in eligible]
    if not names:
        return
    for key in SINGLES:
        values = [scores[r["seed"], r["name"]]["scores"][key] for r in eligible]
        withheld = set(risk.ordered(values, names)[:count])
        for i, row in enumerate(eligible):
            if i not in withheld:
                row["admit"].append("matched_"+key)


def score(rows):
    grouped = defaultdict(list)
    for r in rows:
        if r["admit"]:
            grouped[r["name"]].append(r)
    cases = []
    for group in grouped.values():
        a = group[0]
        if any((v["counts"], v["support"], v["group"]) != (a["counts"], a["support"], a["group"])
               for v in group):
            raise ValueError("Conflicting truth")
        flags = bad.outcomes(a["counts"], a["support"], [(r["camera"][1], r["camera"][2]) for r in group])
        cases.append((flags, [r["admit"] for r in group]))
    result = bad.score(cases, POLICIES)
    for key, data in result.items():
        take = [r for r in rows if key in r["admit"]]
        positive = [r for r in take if r["gate"] == "high"]
        data.update(gates=dict(Counter(r["gate"] for r in take)), high_images=len({r["name"] for r in positive}),
                    images=len({r["name"] for r in take}), episodes=len({r["group"] for r in take}),
                    temporal=sum(r["history"] == "paired" for r in take))
    if any(result[k]["reports"] != result["screen"]["reports"] for k in MATCHED):
        raise ValueError("Unmatched reporting counts")
    # Count one decision per model call, with resampling clustered by episode.
    comparisons = [dict(group=r["group"], gate=r["gate"],
                        matched=[key for key in ("screen", *MATCHED) if key not in r["admit"]]) for r in rows]
    changes = {k: obs.evidence(comparisons, "screen", k) for k in MATCHED}
    known = [r for r in rows if "screen" in r["admit"] and sum(r["counts"][:2])]
    bounds = camera.interval_summary(known)
    if bounds:
        bounds["priority"] = camera.priorities(bounds, 2.)
    return dict(reports=result, changes=changes, comparison=bounds)


def analyze(runs, history, screen):
    rows = audit.join(runs, history, screen)
    decisions = audit.index(screen["rows"])
    frames = audit.index(history["frames"])
    training = {}
    for spec in screen["fits"]:
        seed, fold = spec["seed"], spec["fold"]
        part = [r for r in rows if r["seed"] == seed and decisions[seed, r["name"]]["fold"] == fold]
        cuts = training_scores(runs, screen, seed, fold, spec, {r["group"] for r in part})
        training[f"{seed}-{fold}"] = cuts
        for r in part:
            name = r["name"]
            f = decisions[seed, name]
            held = "margin" not in r["kept"] or r["history"] in guarded.REPEATS
            r["admit"] = accept(f, cuts, held)
            check = guarded.decision(frames[seed, name]["camera"], screen["features"].get(name),
                                     r["history"], spec, preserve_warnings=True)
            if ("screen" in r["admit"]) != (check["estimate"] is not None):
                raise ValueError("Combined policy does not reproduce the camera route")
            if f["scores"] is not None:
                if check["screen"] is None or any(
                        abs(f["scores"][k]-v["score"]) > 1.e-6
                        for k, v in check["screen"]["warnings"].items()):
                    raise ValueError("Recomputed single-frame score changed")
        match_cost(part, decisions)
    return dict(**score(rows), thresholds=training, rows=rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("runs", "replay", "screen", "out"):
        cli.add_argument("--"+name, type=Path, required=True)
    args = cli.parse_args()
    summary = analyze(args.runs, json.loads(args.replay.read_bytes()), json.loads(args.screen.read_bytes()))
    sources = {Path(k).name: sha256_file(Path(k))
               for k in (__file__, guarded.__file__, audit.__file__, args.replay, args.screen)}
    with args.out.open("x") as out:
        json.dump(dict(dev_only=True, runtime_eligible=False, final_test_used=False,
                       selected_after_inspection=True, inputs=sources, **summary), out,
                  allow_nan=False, separators=(",", ":"))
        out.write("\n")


if __name__ == "__main__":
    main()
