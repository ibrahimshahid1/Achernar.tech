"""Offline IBR-111 comparison of provable partial-label order and threshold supervision."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_obstruction_order as order
from ml.eval import coc_obstruction_screen as obs
from ml.eval import coc_preserve_warnings as warnings
from ml.eval import coc_release_audit as audit
from ml.eval import coc_reporting_bounds as bad
from ml.eval import coc_reviewed_sky as guarded
from ml.eval import coc_risk as risk
from ml.eval import coc_risk_inputs as risk_inputs
from ml.eval import coc_sensor_texture as texture
from ml.train import coc_folds as folds
from ml.train import coc_nested as nested

# Frozen registered-history study. Recheck its producer identities and outer
# predictions as well as the actual bytes before running these comparisons.
SCREEN = "b9b2bbb6365933f50ba7c2e83dbccd3db2aa7c009bd17eca9f9e1008e8defcb5"
REPLAY = "d162a3e07533fe81ca54709f1dd7819829c1c110bc1a2e6a074418fe7c21282d"
BUDGETS = (5, 10, 15, 20)
FAMILIES = ("certain", "ordered")
CANDIDATES = tuple(f"{part}_{k}" for part in FAMILIES for k in order.ROUTES)
PRIMARY = "ordered_persistence"
REF = "persistence"
ARMS = (*texture.ARMS, *CANDIDATES)


def match(rows):
    """Retrospective only. Same number of warnings as persistence in this fold."""
    eligible = [r for r in rows if r["scores"] is not None]
    names = [r["name"] for r in eligible]
    count = sum(REF in r["flagged"] for r in eligible)
    for k in ARMS:
        values = [r["scores"][k] for r in eligible]
        for j in risk.ordered(values, names)[:count]:
            eligible[j]["matched"].append(k)
    if any((REF in r["flagged"]) != (REF in r["matched"]) for r in rows):
        raise ValueError("Retrospective reference changed")


def route_cut(training, reference):
    """Transfer a training-only warning count. Tied scores may reduce the count."""
    a = np.sort(np.asarray(training, dtype=float))
    ref = np.asarray(reference)
    if a.ndim != 1 or not len(a) or not np.isfinite(a).all() or ref.shape != a.shape or ref.dtype.kind != "b":
        raise ValueError("Invalid history stratum")
    count = int(ref.sum())
    cutoff = float(a[-count - 1]) if 0 < count < len(a) else None
    return {"n": len(a), "count": count, "cut": cutoff}


def transfer(fit, use, source, models, original):
    """Post-hoc control. Preserve the training tail size in each history stratum."""
    train, paired = order.features(fit, source)
    test, live = order.features(use, source)
    old = original["fits"]
    base = obs.predict(train["appearance"], old["appearance"]["model"])
    if old[REF] is not None:
        base[paired] = obs.predict(train[REF][paired], old[REF]["model"])
    selected = base > original["cuts"][REF]
    flags, calibration, raw_scores = {}, {}, {}
    for prefix, specs in models.items():
        for route in order.ROUTES:
            arm = f"{prefix}_{route}"
            flag = np.zeros(len(use), dtype=bool)
            raw_scores[arm] = np.empty(len(use))
            calibration[arm] = {}
            for label, mask, take in (("paired", paired, live), ("fallback", ~paired, ~live)):
                k = route if label == "paired" and specs[route] else "appearance"
                model = specs[k]["model"]
                # A training stratum with no observations has no empirical
                # budget. Refuse extrapolation to it in this diagnostic.
                if not mask.any():
                    raise ValueError("No training support for history stratum")
                spec = route_cut(order.raw(train[k][mask], model), selected[mask])
                calibration[arm][label] = spec
                raw_scores[arm][take] = order.raw(test[k][take], model)
                if spec["cut"] is None:
                    flag[take] = spec["count"] > 0
                else:
                    flag[take] = raw_scores[arm][take] > spec["cut"]
            flags[arm] = flag
    return flags, calibration, raw_scores


def match_routes(rows):
    """Retrospective diagnostic. Never compute a live cutoff from test ranks."""
    for row in rows:
        row["matched_route"] = [] if row["scores"] else list(ARMS)
    for live in (True, False):
        part = [r for r in rows if r["scores"] and (r["history"] == "paired") == live]
        if not part:
            continue
        count = sum(REF in r["flagged"] for r in part)
        names = [r["name"] for r in part]
        for k in ARMS:
            ix = risk.ordered([r["raw"][k] if k in CANDIDATES else r["scores"][k] for r in part], names)
            for j in ix[:count]:
                part[j]["matched_route"].append(k)


def trial(train, test, seed, fold, truth, source, cuts, original):
    """The three history routes use the same feature tables for both objectives."""
    # Also rejects duplicate names and any episode shared with assessment.
    base, _ = texture.trial(train, test, source, seed, fold)
    fit = [r for r in train if r["x"] is not None]
    use = [r for r in test if r["x"] is not None]
    specs, ranks = {}, {}
    for family in FAMILIES:
        specs[family] = order.models(fit, source, truth, BUDGETS, certain_only=family == "certain")
        result = order.evaluate(use, source, specs[family], BUDGETS)
        ranks.update({f"{family}_{k}": v for k, v in result.items()})
    flags, tails, raw = transfer(fit, use, source, specs, original)
    indices = {r["name"]: i for i, r in enumerate(use)}
    rows = []
    for ref in base:
        item = dict(
            ref, matched=[], tails={}, history=source.get(ref["name"], {}).get("status", "no_geometry")
        )
        if ref["scores"] is None:
            item.update(
                matched=list(ARMS),
                flagged=list(ARMS),
                transferred=list(ARMS),
                tails={b: [REF, *CANDIDATES] for b in BUDGETS},
            )
        else:
            i = indices[ref["name"]]
            item["raw"] = {k: float(v[i]) for k, v in raw.items()}
            item["scores"] = {**ref["scores"], **{k: float(v[i]) for k, (v, _) in ranks.items()}}
            for b in BUDGETS:
                withheld = [REF] if ref["scores"][REF] > cuts[b][REF] else []
                item["tails"][b] = withheld + [k for k, (_, flags) in ranks.items() if flags[b][i]]
            if (REF in item["tails"][10]) != (REF in ref["flagged"]):
                raise ValueError("Training calibration changed")
            item["transferred"] = ref["flagged"] + [k for k, flag in flags.items() if flag[i]]
            item["flagged"] = ref["flagged"] + [k for k in item["tails"][10] if k != REF]
        rows.append(item)
    match(rows)
    match_routes(rows)
    return (
        rows,
        {"seed": seed, "fold": fold, "fits": specs, "reference_cuts": cuts, "training_routes": tails},
        base,
    )


def per_image(rows, key, method, control):
    """One unknown high/low truth per camera image, shared by methods and seeds."""
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["name"]].append(r)
    delta, span = 0, 0
    stability, unknown = defaultdict(Counter), []
    for name, part in sorted(grouped.items()):
        gate = part[0]["gate"]
        if (
            sorted(r["seed"] for r in part) != sorted(folds.SEEDS)
            or len({(r["group"], r["gate"]) for r in part}) != 1
        ):
            raise ValueError("Conflicting or incomplete seed evidence")
        n = sum(method in r[key] for r in part)
        base = sum(control in r[key] for r in part)
        count = stability[gate]
        count["images"] += 1
        count["all"] += int(n == len(part))
        count["majority"] += int(2 * n > len(part))
        count["any"] += int(n > 0)
        if gate == "high":
            delta += base - n  # negative means fewer missed warnings
        elif gate == "low":
            delta += n - base
        elif gate == "ambiguous":
            span += abs(n - base)
            if n != base:
                unknown.append({"name": name, "group": part[0]["group"], "warning_delta": n - base})
        elif gate != "missing" or n != len(part) or n != base:
            raise ValueError("Invalid geometry should always abstain")
    unknown.sort(key=lambda r: (-abs(r["warning_delta"]), r["name"]))
    return {
        "images": stability,
        "known_error_delta": delta,
        "ambiguous_changes": unknown,
        "possible_error_delta": [delta - span, delta + span],
    }


def compare(rows, key):
    as_matched = [{"group": r["group"], "gate": r["gate"], "matched": r[key]} for r in rows]
    comparisons = {}
    for k in (REF, "certain_persistence", "ordered_appearance", "ordered_routed_current"):
        comparisons[k] = obs.evidence(as_matched, PRIMARY, k)
    return {
        "summary": obs.summary(rows, key=key, arms=ARMS),
        "stability": {k: per_image(rows, key, k, REF) for k in ARMS},
        "ordered_persistence_minus": comparisons,
    }


def release(joined, table, key="flagged"):
    """Retain upstream margin, repeat, RGB and history-availability vetoes."""
    groups = defaultdict(list)
    for r in joined:
        flag = table[r["seed"], r["name"]]
        if (r["group"], r["gate"]) != (flag["group"], flag["gate"]):
            raise ValueError("Inconsistent assessment row")
        if "margin" not in r["kept"] or r["history"] in guarded.REPEATS:
            continue
        if "rgb" in flag[key] or "eligible_only" in flag[key]:
            continue
        choices = []
        if REF not in flag[key]:
            choices.append("screen")
            if PRIMARY not in flag[key]:
                choices.append("extra_veto")
        if PRIMARY not in flag[key]:
            choices.append("replace")
        if "certain_persistence" not in flag[key]:
            choices.append("certain")
        if choices:
            groups[r["name"]].append((r, choices))
    cases = []
    for group in groups.values():
        first = group[0][0]
        if any(
            (r["counts"], r["support"], r["group"]) != (first["counts"], first["support"], first["group"])
            for r, _ in group
        ):
            raise ValueError("Different camera truths")
        options = bad.outcomes(
            first["counts"], first["support"], [(r["camera"][1], r["camera"][2]) for r, _ in group]
        )
        cases.append((options, [choices for _, choices in group]))
    arms = ("screen", "replace", "extra_veto", "certain")
    out = bad.score(cases, arms)
    for k in arms:
        eligible = [r for group in groups.values() for r, a in group if k in a]
        out[k].update(
            gates=dict(Counter(r["gate"] for r in eligible)),
            images=len({r["name"] for r in eligible}),
            high_images=len({r["name"] for r in eligible if r["gate"] == "high"}),
        )
    return out


def sealed_blocks(runs, screen):
    """Use the frozen E8 predictor bytes, with no dependency on validation assets.

    The parent texture study pins every outer and double-excluded predictor
    receipt. The outer receipt also contains a validation block. Discard that
    block before accessing any of its rows. No image files are needed here.
    """
    reference = audit.index(screen["rows"])
    inputs, blocks = {}, []
    for seed in folds.SEEDS:
        areas, inputs[f"area-{seed}.json"] = obs.load_area(runs, seed)
        batches = {}
        for pair in (None, *range(len(nested.PAIRS))):
            path = risk_inputs.single_run(runs, seed, pair)
            inputs[path.name] = sha256_file(path)
            if inputs[path.name] != screen["inputs"][path.name]:
                raise ValueError("Changed nested predictor receipt")
            data = json.loads(path.read_bytes())
            if (
                data["pair"] != pair
                or data["seed"] != seed
                or data["runtime_eligible"] is not False
                or data["final_test_used"] is not False
            ):
                raise ValueError("Wrong predictor identity")
            for group in data["groups"]:
                fold = group["fold"]
                if fold is None:
                    continue
                key = pair, fold
                if key in batches:
                    raise ValueError("Repeated predictor block")
                batches[key] = []
                for r in group["frames"]:
                    name = r["name"]
                    ref = reference[seed, name]
                    area = areas[name]["area"]
                    if (
                        ref["fold"] != fold
                        or ref["group"] != r["group"]
                        or ref["gate"] != (area["gate"] if area else "missing")
                    ):
                        raise ValueError("Incorrect fold, episode or proof")
                    batches[key].append(
                        {
                            "name": name,
                            "group": r["group"],
                            "x": obs.as_features(r["camera"]),
                            "gate": ref["gate"],
                        }
                    )
        for outer in range(folds.FOLDS):
            train = []
            for inner in range(folds.FOLDS):
                if outer != inner:
                    pair = nested.PAIRS.index(tuple(sorted((outer, inner))))
                    train.extend(batches[pair, inner])
            test = batches[None, outer]
            if len(train) + len(test) != len(areas) or {r["name"] for r in train + test} != areas.keys():
                raise ValueError("Incomplete training or assessment table")
            blocks.append((train, test, seed, outer))
    return blocks, inputs


def collect(runs, screen_path, replay_path):
    if sha256_file(screen_path) != SCREEN or sha256_file(replay_path) != REPLAY:
        raise ValueError("Use the frozen registered-history comparison")
    screen, replay = (json.loads(path.read_bytes()) for path in (screen_path, replay_path))
    joined = audit.join(runs, replay, screen)
    blocks, inputs = sealed_blocks(runs, screen)
    if inputs != screen["inputs"]:
        raise ValueError("Nested training inputs changed")
    areas, _ = obs.load_area(runs, folds.SEEDS[0])
    truth = {k: v["area"] for k, v in areas.items()}
    specs = {(r["seed"], r["fold"]): r for r in screen["fits"]}
    reference = audit.index(screen["rows"])
    results, trained = [], []
    for train, test, seed, fold in blocks:
        cuts = warnings.training_scores(
            runs, screen, seed, fold, specs[seed, fold], {r["group"] for r in test}
        )
        rows, spec, base = trial(train, test, seed, fold, truth, screen["features"], cuts, specs[seed, fold])
        if any(r != reference[seed, r["name"]] for r in base):
            raise ValueError("Failed to reproduce the earlier obstruction screen")
        trained.append(spec)
        results.extend(rows)
    index = audit.index(results)
    if index.keys() != reference.keys():
        raise ValueError("Incomplete assessment roster")
    sensitivity = {}
    for b in BUDGETS:
        selected = [dict(r, trial=r["tails"][b]) for r in results]
        sensitivity[b] = obs.summary(selected, key="trial", arms=(REF, *CANDIDATES))
    return {
        "dev_only": True,
        "runtime_eligible": False,
        "final_test_used": False,
        "registered": {"texture": SCREEN, "replay": REPLAY},
        "inputs": inputs,
        "code": {
            Path(k).name: sha256_file(Path(k))
            for k in (
                __file__,
                order.__file__,
                audit.__file__,
                warnings.__file__,
                bad.__file__,
                risk.__file__,
                obs.__file__,
                texture.__file__,
            )
        },
        "arms": ARMS,
        "seeds": folds.SEEDS,
        "budgets": BUDGETS,
        "fits": trained,
        "rows": results,
        "prospective": compare(results, "flagged"),
        "matched": compare(results, "matched"),
        "sensitivity": sensitivity,
        "reporting": release(joined, index),
        "post_hoc": {
            "matched_route": compare(results, "matched_route"),
            "training_route": compare(results, "transferred"),
            "reporting": release(joined, index, "transferred"),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("runs", "screen_path", "replay_path", "out"):
        parser.add_argument("--" + key.replace("_", "-"), dest=key, type=Path, required=True)
    params = vars(parser.parse_args())
    out = params.pop("out")
    result = collect(**params)
    with out.open("x") as f:
        json.dump(result, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
