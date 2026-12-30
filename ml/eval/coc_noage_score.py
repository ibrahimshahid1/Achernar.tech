"""Compare matched heads within episodes, then replay unchanged three-seed reporting."""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
from statistics import median

import numpy as np

from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval import coc_cadence_source as cadence, coc_cold_quorum as quorum, coc_cold_start as cold
from ml.eval import coc_e8_summary as metrics, coc_night_replay as night, coc_noage_replay as replay
from ml.eval import coc_repeatability as repeat, coc_reviewed_sky as reviewed, coc_trex as evidence
from ml.train import coc_folds as folds, coc_noage as study


def read(path, digest):
    return json.loads(evidence.checked(path, digest))


def index(rows):
    result = {(r["seed"], r["name"]): r for r in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate exposure")
    return result


def collect(root, models, references):
    members, receipts = {}, {}
    for seed in folds.SEEDS:
        for fold in range(folds.FOLDS):
            path = root / f"{seed}-{fold}.json"
            trained = models / str(seed) / str(fold)
            report = json.loads(path.read_text())
            study.load(trained, seed, fold)
            if (report["seed"] != seed or report["fold"] != fold
                    or report["code"] != sha256_file(replay.__file__)
                    or report["model_receipt"] != sha256_file(trained / "receipt.json")
                    or report["registered"] != cold.REPLAY_SHA or report["runtime_eligible"] is not False
                    or report["dev_only"] is not True or report["final_test_used"] is not False):
                raise ValueError("Unexpected replay or model")
            receipts[path.name] = sha256_file(path)
            for item in report["rows"]:
                key = seed, item["name"]
                ref = references[key]
                if (key in members or ref["age"] != item["age"] or ref["group"] != item["group"]
                        or ref["fold"] != fold or ref["history"] != "paired"
                        or set(item["views"]) != set(replay.ARMS) or set(item["counts"]) != set(replay.ARMS)):
                    raise ValueError("Wrong replay population")
                archived = ref["camera"]
                for arm, v in item["views"].items():
                    if (any(v[k] != archived[k] for k in ("support", "visible", "blocked", "current_cloud"))
                            or not 0 <= v["cloud"] <= v["visible"] or v["visible"] <= 0
                            or (arm == "archived" and v["cloud"] != archived["cloud"])):
                        raise ValueError("Changed visibility or reference estimate")
                counts = np.asarray([item["counts"][arm] for arm in replay.ARMS]).reshape(-1, 3, 3)
                if (item["counts"]["archived"] != ref["counts"]["guarded"] or (counts < 0).any()
                        or not (counts.sum(-1) == counts[0].sum(-1)).all()
                        or not (counts[:, :, 2] == counts[0, :, 2]).all()):
                    raise ValueError("Annotation support or obstruction drift")
                members[key] = item
    if members.keys() != {k for k, r in references.items() if r["history"] == "paired"}:
        raise ValueError("Missing paired predictions")
    return members, receipts


def fraction(view):
    return Fraction(view["cloud"], view["visible"]) if view else None


def report(view, ref, features, specs):
    return reviewed.decision(view, features.get(ref["name"]), ref["history"],
                             specs[ref["seed"], ref["fold"]], preserve_warnings=True)


def combine(views, decisions):
    """Three approvals with the existing 100 pp spread bound."""
    if len(views) != 3 or len(decisions) != 3:
        raise ValueError("Incomplete decision set")
    allowed = []
    for v, d in zip(views, decisions, strict=True):
        if d["estimate"] is not None:
            if d["abstain"] or v is None or float(fraction(v)) != d["estimate"]:
                raise ValueError("Inconsistent estimate")
            allowed.append(fraction(v))
        elif not d["abstain"]:
            raise ValueError("Missing reason")
    return median(allowed) if len(allowed) == 3 else None


def compare(rows, arm, baseline):
    deltas, groups, shifts = [], [], []
    for row in rows:
        a, b = row["values"][arm], row["values"][baseline]
        if a is None or b is None:
            continue
        interval = night.error_change(row["counts"], row["support"], a, b)
        if interval is not None:
            deltas.append(interval)
            groups.append(row["episode"])
            shifts.append(float(a-b)*100)
    if not deltas:
        return dict(images=0)
    result = dict(images=len(shifts), different=sum(v != 0 for v in shifts),
                  median_absolute_change_pp=median(map(abs, shifts)), median_signed_change_pp=median(shifts),
                  certain_wins=sum(b < 0 for a, b in deltas), certain_losses=sum(a > 0 for a, b in deltas),
                  exposure_mean_pp=np.mean(deltas, axis=0).tolist())
    if len(set(groups)) > 1:
        stats = night.paired_bootstrap(groups, deltas)
        omissions = np.asarray(list(stats.pop("omit_one_group").values()))
        result.update(bootstrap=stats, omit_one_group_envelope_pp=[
            float(omissions[:, 0].min()), float(omissions[:, 1].max())])
    return result


def policy(rows, arm, baseline="archived"):
    count = Counter()
    differences = [0, 0]
    for r in rows:
        a, b = r["reports"][arm], r["reports"][baseline]
        count["issued"] += a is not None
        count["added"] += a is not None and b is None
        count["withdrawn"] += a is None and b is not None
        if a is not None:
            count[repeat.truth_bounds(r["counts"], r["support"], a)] += 1
            count["known_high_obstruction"] += r["gate"] == "high"
        lo, hi = night.bad_change(r, a, b)
        differences[0] += lo
        differences[1] += hi
    return dict(count, bad_count_delta=differences)


def annotated(rows, members):
    names = replay.ARMS
    groups = sorted({r["episode"] for r in rows})
    grouped = np.zeros((len(folds.SEEDS), len(groups), len(names), 9), dtype=np.int64)
    for row in rows:
        for i, seed in enumerate(folds.SEEDS):
            counts = members[seed, row["name"]]["counts"]
            grouped[i, groups.index(row["episode"])] += np.asarray([counts[key] for key in names])
    totals = grouped.sum(1)
    return dict(by_arm={k: metrics.arm_summary(totals[:, i]) for i, k in enumerate(names)},
                comparisons=metrics.differences(grouped, names, [("noage", k) for k in names if k != "noage"]))


def summarize(rows, members):
    pairs = [r for r in rows if r["original_history"] == "paired"]
    if len(rows) != 645 or len(pairs) != 166 or len({r["episode"] for r in pairs}) != 76:
        raise ValueError("Changed registered population")
    contrasts = [("noage", baseline) for baseline in replay.ARMS if baseline != "noage"]
    contrasts.append(("clock", "archived"))
    groupings = dict(paired=pairs, proven_low=[r for r in pairs if r["gate"] == "low"],
                     known_visible=[r for r in pairs if sum(r["counts"][:2])],
                     short=[r for r in pairs if cadence.stratum(r["age"]) == "short"],
                     long=[r for r in pairs if cadence.stratum(r["age"]) == "long"])
    summaries = {k: {a+"_minus_"+b: compare(group, a, b) for a, b in contrasts}
                 for k, group in groupings.items()}
    policies = {k: policy(rows, k) for k in replay.POLICIES}
    policies["noage_vs_clock"] = policy(rows, "noage", "clock")
    return dict(images=len(rows), verified_pairs=len(pairs), fallback=len(rows)-len(pairs),
                by_history=dict(Counter(r["original_history"] for r in rows)),
                reporting=policies, paired_native=annotated(pairs, members), mae=summaries)


def check_joint(row, ref, verified):
    """Require the registered image and the same prediction in both independent replays."""
    bounded, mixed, original = row["bounded"], row["joint"], ref["camera"]
    if (ref["history"] == "paired") != (verified is not None):
        raise ValueError("History route changed")
    if original is None:
        if bounded is not None or mixed is not None or verified is not None:
            raise ValueError("Cannot score an unknown aperture")
        return
    for view in (bounded, mixed):
        if (any(view[k] != original[k] for k in ("visible", "blocked", "support", "rgb_features"))
                or not 0 <= view["cloud"] <= view["visible"]
                or view["current_cloud"] != bounded["cloud"]):
            raise ValueError("New head changed visibility or fallback")
    if verified is None:
        if mixed != bounded:
            raise ValueError("Unverified history used")
    elif any(mixed[k] != v for k, v in verified["views"]["noage"].items()
             if k not in ("different", "current_cloud")):
        raise ValueError("Independent temporal replay changed")


def collect_joint(root, corrections, models, references, members):
    from ml.eval import coc_noage_joint as experiment

    expected = experiment.transfer.sources()
    items, receipts = {}, {}
    for seed in folds.SEEDS:
        folder = corrections / str(seed)
        development = folder / "development.json"
        study_fit = json.loads(development.read_text())
        if (study_fit["seed"] != seed or study_fit["sources"] != expected
                or study_fit["plan"] != study.e8.PLAN_SHA or study_fit["split"] != folds.SPLIT_SHA
                or study_fit["counts"] != sha256_file(folder / "development.jsonl")
                or any(study_fit[k] != v for k, v in experiment.transfer.FLAGS.items())):
            raise ValueError("Changed bounded model or source")
        for fold in range(folds.FOLDS):
            path = root / f"{seed}-{fold}.json"
            report = json.loads(path.read_text())
            if (report["seed"] != seed or report["fold"] != fold
                    or report["code"] != sha256_file(experiment.__file__)
                    or report["registered"] != cold.REPLAY_SHA
                    or report["noage"] != sha256_file(models / str(seed) / str(fold) / "receipt.json")
                    or report["bounded"] != sha256_file(development)
                    or report["runtime_eligible"] is not False or report["final_test_used"] is not False):
                raise ValueError("Changed combined study")
            receipts[path.name] = sha256_file(path)
            for item in report["rows"]:
                key = seed, item["name"]
                if key in items or references[key]["fold"] != fold:
                    raise ValueError("Wrong joint population")
                check_joint(item, references[key], members.get(key))
                items[key] = item
    if items.keys() != references.keys():
        raise ValueError("Incomplete combined replay")
    return items, receipts


def joint_score(row, refs, items, features, specs):
    views = [items[r["seed"], row["name"]] for r in refs]
    mixed = [v["joint"] for v in views]
    approval = [report(v, r, features, specs) for v, r in zip(mixed, refs, strict=True)]
    row["reports"]["joint"] = combine(mixed, approval)
    row["joint_vetoes"] = sorted({reason for decision in approval for reason in decision["abstain"]})
    for key in ("bounded", "joint"):
        row["values"][key] = median(fraction(v[key]) for v in views) if all(mixed) else None
    legacy = [r["camera"] for r in refs]
    value = median(Fraction(v["current_cloud"], v["visible"]) for v in legacy) if all(legacy) else None
    if row["values"].setdefault("current", value) != value:
        raise ValueError("Single-frame prediction changed")
    if row["original_history"] != "paired" and row["reports"]["noage"] is not None:
        # The quorum fails as soon as one seed abstains. Keep the worst
        # low-margin share on the same previously reportable frames.
        row["fallback_uncertainty"] = {k: max(v["uncertain"] / v["visible"] for v in group)
                                       for k, group in (("prior", legacy), ("bounded", mixed))}


def withdrawals(rows):
    """Count mutually exclusive sets of reasons at image level across all seeds."""
    lost = [r for r in rows if r["reports"]["noage"] is not None and r["reports"]["joint"] is None]
    if any(not r["joint_vetoes"] for r in lost):
        raise ValueError("Missing veto on withdrawn report")
    result = dict(images=len(lost), reasons=dict(Counter("+".join(r["joint_vetoes"]) for r in lost)))
    if lost and all("fallback_uncertainty" in r for r in lost):
        result["median_worst_seed_low_margin_fraction"] = {
            key: median(r["fallback_uncertainty"][key] for r in lost) for key in ("prior", "bounded")}
    return result


def combined_summary(rows):
    paired = [r for r in rows if r["original_history"] == "paired"]
    fallback = [r for r in rows if r["original_history"] != "paired"]
    return dict(bounded_minus_current=compare(rows, "bounded", "current"),
                fallback_bounded_minus_current=compare(fallback, "bounded", "current"),
                joint_minus_archived=compare(rows, "joint", "archived"),
                paired_noage_minus_bounded=compare(paired, "noage", "bounded"),
                joint_policy_vs_archived=policy(rows, "joint"),
                joint_policy_vs_noage=policy(rows, "joint", "noage"),
                withdrawals_vs_noage=dict(paired=withdrawals(paired), fallback=withdrawals(fallback)),
                joint_policy_vs_noage_paired=policy(paired, "joint", "noage"),
                joint_policy_vs_noage_fallback=policy(fallback, "joint", "noage"))


def run(registered, screen, decisions, survey, models, predictions, out, joint=None, corrections=None):
    if (joint is None) != (corrections is None):
        raise ValueError("Specify both combined replay inputs")
    if out.exists():
        raise FileExistsError(out)
    originals = index(read(registered, cold.REPLAY_SHA)["frames"])
    trust = read(screen, cold.SCREEN_SHA)
    specs = {(r["seed"], r["fold"]): r for r in trust["fits"]}
    approved = index(read(decisions, quorum.ROWS))
    rows = read(survey, night.REPLAY)["rows"]
    if set(originals) != set(approved) or set(originals) != {
            (s, row["name"]) for row in rows for s in folds.SEEDS}:
        raise ValueError("Unpaired survey")
    members, receipts = collect(predictions, models, originals)
    joint_receipts = None
    if joint is not None:
        mixed, joint_receipts = collect_joint(joint, corrections, models, originals, members)
    for row in rows:
        refs = [originals[s, row["name"]] for s in folds.SEEDS]
        paired = row["original_history"] == "paired"
        row["age"] = refs[0]["age"]
        row["reports"], row["values"] = {}, {}
        for k in replay.ARMS if paired else replay.POLICIES:
            views, outcomes = [], []
            for r in refs:
                key = r["seed"], r["name"]
                if (r["history"], r["age"], r["group"], r["fold"]) != (
                        row["original_history"], row["age"], row["episode"], row["fold"]):
                    raise ValueError("Changed group or history")
                v = members[key]["views"][k] if paired else r["camera"]
                views.append(v)
                if k not in replay.POLICIES:
                    continue
                d = report(v, r, trust["features"], specs)
                if k == "archived" and cold.decision_bits(d, v) != approved[key]["outcomes"]["registered"]:
                    raise ValueError("Historical screen decisions changed")
                outcomes.append(d)
            row["values"][k] = median(map(fraction, views)) if all(views) else None
            if k in replay.POLICIES:
                row["reports"][k] = combine(views, outcomes)
        emitted = row["modes"]["registered"]["predictions"].get(quorum.PRIMARY)
        if (row["reports"]["archived"] != (Fraction(*emitted["ratio"]) if emitted else None)
                or (not paired and len(set(row["reports"].values())) != 1)):
            raise ValueError("Changed historical policy or fallback")
        if joint is not None:
            joint_score(row, refs, mixed, trust["features"], specs)
    result = summarize(rows, members)
    result["max_rgb_delta"] = max(item["max_rgb_delta"] for item in members.values())
    if joint is not None:
        result["combined"] = combined_summary(rows)
        result["joint_predictions"] = joint_receipts
    for row in rows:
        del row["modes"]
        for key in ("values", "reports"):
            row[key] = {k: [v.numerator, v.denominator] if v is not None else None for k, v in row[key].items()}
    write_json(out, dict(runtime_eligible=False, final_test_used=False, dev_only=True,
                         code=sha256_file(__file__), source=sha256_file(replay.__file__),
                         replay=cold.REPLAY_SHA, survey=night.REPLAY, screen=cold.SCREEN_SHA,
                         decisions=quorum.ROWS, predictions=receipts, rows=rows,
                         interpretation="MAE changes in pp share one feasible truth per image. "
                         "Negative favors the first named model. Pooled IoU uses annotated native pixels only. "
                         "Reports are offline replay decisions and duplicate controls can never issue reports.",
                         **result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("registered", "screen", "decisions", "survey", "models", "predictions", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--joint", type=Path)
    parser.add_argument("--corrections", type=Path)
    run(**vars(parser.parse_args()))
