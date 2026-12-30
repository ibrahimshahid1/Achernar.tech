"""Score cloud probability calibration and the actual three-approval reporting rule."""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
from statistics import median

from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval import coc_calibration_metrics as metrics, coc_calibration_replay as replay
from ml.eval import coc_cold_start as cold, coc_noage_score as score, coc_transfer_correction as transfer
from ml.train import coc_folds as folds, coc_margin_calibration as calibration


def read_members(predictions, fits):
    members, receipts = {}, {}
    for seed in folds.SEEDS:
        path = predictions / f"{seed}.json"
        fit = fits / str(seed) / "calibration.json"
        meta = json.loads(fit.read_bytes())
        data = json.loads(path.read_bytes())
        if (data["code"] != sha256_file(replay.__file__) or data["reference"] != replay.COMBINED
                or meta["seed"] != seed or data["seed"] != seed or data["calibration"] != sha256_file(fit)
                or meta["source"] != sha256_file(calibration.__file__) or len(data["rows"]) != 645
                or any(data[k] != v for k, v in transfer.FLAGS.items())):
            raise ValueError("Changed held-out trial")
        receipts[seed] = dict(fit=data["calibration"], replay=sha256_file(path))
        for entry in data["rows"]:
            key = seed, entry["name"]
            if key in members or set(entry["arms"]) != set(replay.ARMS):
                raise ValueError("Duplicate or missing result")
            members[key] = entry
    return members, receipts


def ratio(pair):
    return None if pair is None else Fraction(*pair)


def join(row, members, originals, features, specs):
    keys = [(s, row["name"]) for s in folds.SEEDS]
    refs = [originals[key] for key in keys]
    entries = [members[key] for key in keys]
    old_reports, old_values = row["reports"], row["values"]
    row.update(members=entries, reports={}, values={}, quality={}, vetoes={})
    if (any((v["fold"], v["group"]) != (row["fold"], row["episode"]) for v in entries)
            or len({(v["brightness"], v["era"]) for v in entries}) != 1):
        raise ValueError("Unpaired exposure metadata")
    row.update(brightness=entries[0]["brightness"], era=entries[0]["era"])
    for method in replay.ARMS:
        views = [v["arms"][method]["routed"] for v in entries]
        current = [v["arms"][method]["single"] for v in entries]
        decisions = [score.report(v, ref, features, specs) for v, ref in zip(views, refs, strict=True)]
        row["reports"][method] = score.combine(views, decisions)
        row["vetoes"][method] = sorted({reason for d in decisions for reason in d["abstain"]})
        if all(views):
            for ref, v, c in zip(refs, views, current, strict=True):
                if (any(v[k] != ref["camera"][k] for k in ("visible", "blocked", "support", "rgb_features"))
                        or v["current_cloud"] != c["cloud"] or not 0 <= v["cloud"] <= v["visible"]
                        or (ref["history"] != "paired" and v != c)):
                    raise ValueError("Changed camera support or history")
            row["quality"][method] = max(Fraction(v["uncertain"], v["visible"]) for v in views)
            row["values"][method] = median(map(score.fraction, views))
            row["values"]["single_"+method] = median(map(score.fraction, current))
        else:
            if row["gate"] != "missing" or any(views) or any(current):
                raise ValueError("Unrecognized missing camera")
            row["values"][method] = row["values"]["single_"+method] = None
    for arm, prior, single in (("weighted_current", "noage", "current"), ("bounded", "joint", "bounded")):
        if (row["reports"][arm] != ratio(old_reports[prior]) or row["values"][arm] != ratio(old_values[prior])
                or row["values"]["single_"+arm] != ratio(old_values[single])):
            raise ValueError("Frozen report or pre-gate estimate changed")
    if (row["values"]["temperature"] != row["values"]["bounded"]
            or row["values"]["single_temperature"] != row["values"]["single_bounded"]
            or (row["original_history"] == "paired" and len({row["values"][a] for a in replay.ARMS}) != 1)):
        raise ValueError("Calibration affected an invariant estimate")


def equal_coverage(rows, arm, baseline):
    """Compare at the lower approved count. Never drop a guard or use labels to rank."""
    def approved(name):
        return sorted((r for r in rows if r["reports"][name] is not None),
                      key=lambda r: (r["quality"][name], r["name"]))

    a, b = approved(arm), approved(baseline)
    n = min(len(a), len(b))
    keep = {m: {r["name"] for r in ranked[:n]} for m, ranked in ((arm, a), (baseline, b))}
    limited = [dict(r, reports={m: r["reports"][m] if r["name"] in ids else None
                                for m, ids in keep.items()}) for r in rows]
    return dict(per_arm=n, shared=len(keep[arm] & keep[baseline]),
                candidate=score.policy(limited, arm, baseline),
                comparator=score.policy(limited, baseline, arm))


def compare_policy(rows, method, reference):
    common = [dict(r, values=r["reports"]) for r in rows]
    lost = [r for r in rows if r["reports"][reference] is not None and r["reports"][method] is None]
    recovered = [r for r in rows if r["reports"][reference] is None and r["reports"][method] is not None]
    result = score.policy(rows, method, reference)
    result.update(comparable_mae=score.compare(common, method, reference),
                  withdrawals=dict(Counter("+".join(r["vetoes"][method]) for r in lost)),
                  additions=dict(Counter("+".join(r["vetoes"][reference]) for r in recovered)),
                  matched_coverage=equal_coverage(rows, method, reference))
    return result


def run(registered, screen, prior, predictions, fits, out):
    if out.exists():
        raise FileExistsError(out)
    originals = score.index(score.read(registered, cold.REPLAY_SHA)["frames"])
    trust = score.read(screen, cold.SCREEN_SHA)
    specs = {(r["seed"], r["fold"]): r for r in trust["fits"]}
    rows = score.read(prior / "reviewed/combined.json", replay.COMBINED)["rows"]
    members, receipts = read_members(predictions, fits)
    if members.keys() != originals.keys() or len(rows) != 645:
        raise ValueError("Different development roster")
    for row in rows:
        join(row, members, originals, trust["features"], specs)
    reporting = {a: score.policy(rows, a, "weighted_current") for a in replay.ARMS}
    if reporting["weighted_current"]["issued"] != 144 or reporting["bounded"]["issued"] != 20:
        raise ValueError("Changed frozen baseline")
    lost = [r for r in rows if r["original_history"] != "paired"
            and r["reports"]["weighted_current"] is not None and r["reports"]["bounded"] is None]
    if len(lost) != 121:
        raise ValueError("Unexpected prior low-margin cohort")
    comparisons = {a+"_minus_"+b: compare_policy(rows, a, b)
                   for a in calibration.METHODS for b in ("bounded", "weighted_current")}
    strata = {k: [r for r in rows if (r["original_history"] == "paired") == paired]
              for k, paired in (("fallback", False), ("paired", True))}
    result = dict(
        images=len(rows), reporting=reporting, comparisons=comparisons,
        by_route={k: {a: score.policy(items, a, "weighted_current") for a in replay.ARMS}
                  for k, items in strata.items()},
        old_withdrawals={a: dict(approved=sum(r["reports"][a] is not None for r in lost),
                                 median_worst_uncertain=float(median(r["quality"][a] for r in lost)))
                         for a in replay.ARMS},
        single_mae={a: score.compare(rows, "single_"+a, "single_bounded") for a in replay.ARMS},
        reliability=metrics.aggregate(rows), exposure=metrics.slices(rows),
        seeds={s: metrics.aggregate([dict(r, members=[r["members"][i]]) for r in rows], draws=0)
               for i, s in enumerate(folds.SEEDS)},
        receipts=receipts, code=sha256_file(__file__), metrics=sha256_file(metrics.__file__),
        interpretation=[
            "Equal-episode proper scores use 128-grid human visible labels with RGB visibility. "
            "The old weighted_current and bounded comparators both use clock-free verified histories.",
            "Reliability uses ten equal-width bins. ECE is descriptive. Paired bootstrap resamples episodes.",
            "Reports require three approvals. Matched coverage retains the same number in both arms by "
            "lowest worst-seed uncertain share, breaking ties by exposure ID. No veto is relaxed.",
            "Error ranges on the registered camera share one incomplete reference per exposure. Negative "
            "deltas favor the first method. No new ground truth, reserved evaluation or release."],
        **transfer.FLAGS)
    write_json(out, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("registered", "screen", "prior", "predictions", "fits", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    run(**vars(parser.parse_args()))
