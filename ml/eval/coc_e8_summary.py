"""Verify E8 folds and compare paired predictions by observing episode."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from ml.coc.calibration_split import calibration_split
from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_e8 as e8
from ml.eval import coc_history_ablation as intervention
from ml.eval.coc_episode_audit import DATES
from ml.train import coc_folds as folds, coc_residual as residual


E4_COSINE = {
    17: "0f682bdfa39ee4c85ac13ea2f66c353c986378d7c6ddf225dfe751d03ec2c96f",
    18: "12e3392fc483617a7a9c852cb2769a048dcd9a9fe45f9535cd308ada7c112880",
    19: "94c120e8b45185f3ad8172b0db5ada52361df67dbd1200b1946efab9bb49302a",
}


def source_matches(record, ablation=False):
    expected = e8.sources()
    if ablation:
        expected["ablation"] = sha256_file(Path(intervention.__file__))
    # The frozen E7 cluster snapshot of coc_native.py includes one additional
    # trailing newline. Verify the exact alternate bytes, never ignore a file.
    native = Path(e8.coc_native.__file__).read_bytes()
    return record in (expected, {**expected, "coc_native.py": hashlib.sha256(native+b"\n").hexdigest()})


def arms(validation):
    prefixes = ("", "cross_") if validation else ("",)
    learned = [prefix+weight+"_"+inputs for prefix in prefixes for weight in residual.WEIGHTS
               for inputs in residual.INPUTS]
    names = learned + list(residual.CONTROLS)
    return ("original", *names, *("routed_"+name for name in names))


def verify_counts(row, names):
    if set(row["counts"]) != set(names):
        raise ValueError("Unpaired E8 arms")
    counts = np.asarray([row["counts"][k] for k in names])
    if (counts.shape != (len(names), 9) or counts.dtype.kind not in "iu"
            or np.any(counts < 0) or np.any(counts > 512*512)):
        raise ValueError("Malformed native counts")
    cm = counts.reshape(-1, 3, 3)
    if cm[0].sum() > 512*512 or not (cm.sum(-1) == cm[0].sum(-1)).all():
        raise ValueError("Label support differs across methods")
    for i, name in enumerate(names):
        if name.startswith("routed_") and not (cm[i, :, 2] == cm[0, :, 2]).all():
            raise ValueError("Fixed obstruction column changed")
    if row["age"] == 0 and not (cm == cm[0]).all():
        raise ValueError("Cold start mismatch")
    return counts


def collect(human, source, runs, validation, ablation=False):
    if ablation and not validation:
        raise ValueError("History intervention is a validation diagnostic only")
    if sha256_file(source / "manifest.json") != e8.MANIFEST_SHA:
        raise ValueError("Unexpected E7 manifest")
    history = json.loads((source / "manifest.json").read_text())
    fitting, plan = folds.roster(human)
    expected = fitting
    if validation:
        expected = [r for r in map(json.loads, (human/"records.jsonl").read_text().splitlines())
                    if r["split"] == "validation"]
    expected = {r["sample_id"]: r for r in expected}
    names = arms(validation)
    changes = {}
    if ablation:
        heads = ("weighted_current", "weighted_temporal", *intervention.MASKS, *residual.CONTROLS)
        names = ("original", *heads, *("routed_"+k for k in heads))
    views = []
    for seed in folds.SEEDS:
        scored = {}
        bases = []
        fit_sizes, fit_counts = {}, {}
        for i in range(0 if ablation else folds.FOLDS):
            root = runs / "base" / f"{seed}-{i}"
            run = json.loads((root / "run.json").read_text())
            if (run["seed"] != seed or run["split"] != folds.partition(human, i)
                    or run["source_sha256"] != sha256_file(Path(folds.__file__))
                    or sha256_file(root/"last.pt") != run["checkpoint"]
                    or len(run["history"]) != folds.EPOCHS
                    or run["runtime_eligible"] or run["final_test_used"]):
                raise ValueError("Invalid fold model provenance")
            bases.append(run["checkpoint"])
            fit_sizes[i], fit_counts[i] = len(run["split"]["fit"]), run["training_counts"]
        for i in ([None] if validation else range(folds.FOLDS)):
            root = runs / "validation" / str(seed) if validation else runs / "cv" / f"{seed}-{i}"
            if ablation:
                root = runs / "correlation" / str(seed)
                r = json.loads((root/"result.json").read_text())
                if (r["reference"] != e8.E7_REPORTS[seed] or not r["post_hoc"]
                        or r["masks"] != {k: list(v) for k, v in intervention.MASKS.items()}):
                    raise ValueError("Invalid history intervention")
            else:
                r = json.loads((root/"trial.json").read_text())
                if (r["fold"] != i or r["plan"] != e8.PLAN_SHA or r["manifest"] != e8.MANIFEST_SHA
                        or r["cross_models"] != (bases if validation else [])
                        or r["base"] != (E4_COSINE[seed] if validation else bases[i])
                        or r["fit_images"] != (len(fitting) if validation else fit_sizes[i])
                        or r["fit_counts"] != (e8.coc_e5.FIT_PIXELS[folds.SIZE] if validation else fit_counts[i])):
                    raise ValueError("Invalid residual fitting provenance")
            if (r["seed"] != seed or not source_matches(r["source"], ablation)
                    or r["heads"] != sha256_file(root/"heads.pt")
                    or r["runtime_eligible"] or r["final_test_used"]):
                raise ValueError("Invalid E8 trial provenance")
            for item in r["frames"]:
                k = item["name"]
                if (k not in expected or k in scored or expected[k]["split_group"] != item["group"]
                        or item["era"] != expected[k]["camera_era"]
                        or item["age"] != (history[k] or {}).get("seconds", 0)
                        or (not validation and plan[item["group"]] != i)):
                    raise ValueError("Duplicate, mismatched or in-sample target")
                change = item["change"]
                if (not 0 <= change <= 1 or changes.setdefault(k, change) != change):
                    raise ValueError("Invalid or inconsistent image change")
                counts = verify_counts(item, names)
                truth = [expected[k]["pixel_counts"][str(c)] for c in range(3)]
                if counts[0].reshape(3, 3).sum(-1).tolist() != truth:
                    raise ValueError("Native label support changed")
                scored[k] = counts
        if scored.keys() != expected.keys():
            raise ValueError("Missing development images")
        views.append(np.stack([scored[k] for k in expected]))
    rows = [dict(row, change=changes[k]) for k, row in expected.items()]
    return rows, names, np.stack(views), history


def ratio(a, b):
    return np.divide(a, b, out=np.full_like(a, np.nan, dtype=np.float64), where=b > 0)


def metrics(counts):
    cm = counts.reshape(*counts.shape[:-1], 3, 3)
    true, predicted = cm.sum(-1), cm.sum(-2)
    tp = cm.diagonal(axis1=-2, axis2=-1)
    out = {}
    for label, i in (("cloud", 1), ("contamination", 2)):
        out[label+"_iou"] = ratio(tp[..., i], true[..., i]+predicted[..., i]-tp[..., i])
        out[label+"_recall"] = ratio(tp[..., i], true[..., i])
        out[label+"_precision"] = ratio(tp[..., i], predicted[..., i])
    out["sky_recall"] = ratio(tp[..., 0], true[..., 0])
    out["sky_to_contamination"] = ratio(cm[..., 0, 2], true[..., 0])
    out["cloud_to_contamination"] = ratio(cm[..., 1, 2], true[..., 1])
    return out


def finite(v):
    return float(v) if np.isfinite(v) else None


def arm_summary(a):
    pooled = a.sum(0)
    return dict(confusion=pooled.reshape(3, 3).tolist(),
                pooled={k: finite(v) for k, v in metrics(pooled).items()},
                by_seed={k: list(map(finite, v)) for k, v in metrics(a).items()})


def differences(grouped, names, pairs, draws=10000):
    """Resample the same episodes for both methods and all model seeds."""
    n = grouped.shape[1]
    pooled = grouped.sum(0)
    seed = metrics(grouped.sum(1))
    totals = metrics(pooled.sum(0))
    weights = np.random.default_rng(17).multinomial(n, np.full(n, 1/n), size=draws)
    bootstrap = metrics((weights.astype(float) @ pooled.reshape(n, -1)).reshape(draws, len(names), 9))
    report = {}
    for candidate, control in pairs:
        i, j = names.index(candidate), names.index(control)
        results = {}
        for k in totals:
            delta = bootstrap[k][:, i] - bootstrap[k][:, j]
            valid = delta[np.isfinite(delta)]
            results[k] = dict(delta=finite(totals[k][i]-totals[k][j]),
                              by_seed=list(map(finite, seed[k][:, i]-seed[k][:, j])),
                              paired_95=np.quantile(valid, [.025, .975]).tolist() if n >= 2 and len(valid) else None,
                              valid_draws=len(valid))
        report[candidate+"-minus-"+control] = results
    return report


def summarize(rows, names, data, history, validation, ablation=False, extra_pairs=None):
    groups = defaultdict(list)
    slices = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["split_group"]].append(i)
        slices[row["camera_era"]].append(i)
        key = row["sample_id"]
        age = (history[key] or {}).get("seconds", 0)
        if age:
            slices["eligible"].append(i)
            if "change" in row:
                # Descriptive bins, never used by the detector or the split.
                slices["change_below_2pct" if row["change"] < .02 else
                       "change_below_10pct" if row["change"] < .10 else "change_10pct_or_more"].append(i)
        slices["absent" if not age else "short" if age < 300 else "typical" if age <= 450 else "long"].append(i)
        if validation:
            slices["four" if key[:10] in DATES else "others"].append(i)
    grouped = np.stack([data[:, ii].sum(1) for ii in groups.values()], axis=1)

    def subset(ii):
        values = data[:, ii].sum(1)
        return dict(images=len(ii), episodes=len({rows[i]["split_group"] for i in ii}),
                    arms={k: arm_summary(values[:, j]) for j, k in enumerate(names)})

    pairs = [(a, "original") for a in names if a != "original"]
    if extra_pairs is not None:
        return dict(all=subset(list(range(len(rows)))), by_slice={k: subset(v) for k, v in slices.items()},
                    comparisons=differences(grouped, names, pairs+extra_pairs), post_hoc=True)
    if ablation:
        for mode in ("", "routed_"):
            for control in ("weighted_current", "weighted_temporal"):
                pairs.extend((mode+k, mode+control) for k in intervention.MASKS)
        return dict(all=subset(list(range(len(rows)))), by_slice={k: subset(v) for k, v in slices.items()},
                    comparisons=differences(grouped, names, pairs), post_hoc=True)
    for prefix in (("", "cross_") if validation else ("",)):
        for mode in ("", "routed_"):
            for weight in residual.WEIGHTS:
                start = mode+prefix+weight+"_"
                pairs.append((start+"temporal", start+"current"))
            for inputs in residual.INPUTS:
                pairs.append((mode+prefix+"equal_"+inputs, mode+prefix+"weighted_"+inputs))
        for k in residual.CONTROLS:
            if not prefix:
                pairs.append(("routed_weighted_temporal", "routed_"+k))
    if validation:
        for k in names:
            if k.startswith(("cross_", "routed_cross_")):
                pairs.append((k, k.replace("cross_", "")))
    comparisons = differences(grouped, names, pairs)
    primary = comparisons["routed_weighted_temporal-minus-routed_weighted_current"]
    iou = primary["cloud_iou"]
    passes = (all(x is not None and x > 0 for x in iou["by_seed"]) and iou["paired_95"] is not None
              and iou["paired_95"][0] > 0 and primary["cloud_recall"]["delta"] >= 0)
    return dict(all=subset(list(range(len(rows)))), by_slice={k: subset(v) for k, v in slices.items()},
                comparisons=comparisons, passes_primary_check=passes if not validation else None)


def assess(human, source, runs, validation=False, ablation=False):
    validation = validation or ablation
    rows, names, data, history = collect(human, source, runs, validation, ablation)
    result = summarize(rows, names, data, history, validation, ablation)
    result.update(seeds=list(folds.SEEDS), split=folds.fingerprint(calibration_split(human)),
                  validation=validation, final_test_used=False, runtime_eligible=False)
    name = "correlation.json" if ablation else "validation.json" if validation else "cv.json"
    with (runs/name).open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("human", "source", "runs"):
        cli.add_argument("--"+arg, type=Path, required=True)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--validation", action="store_true", help="Report diagnostic E4 validation instead")
    mode.add_argument("--ablation", action="store_true", help="Report post-hoc history interventions")
    assess(**vars(cli.parse_args()))
