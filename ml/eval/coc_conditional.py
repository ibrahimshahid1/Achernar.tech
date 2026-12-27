"""Post-hoc check of separate obstruction and conditional fraction-error risks.

Uses only the frozen nested camera summaries. Data loading checks the earlier
receipt and the one-stage rule before reporting any new comparison.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_reporting_bounds as bounds
from ml.eval import coc_risk as risk
from ml.eval import coc_risk_inputs as inputs
from ml.train import coc_folds as folds
from ml.train import coc_nested as nested

CONTROLS = (*risk.CONTROL, "one_stage", "max_percentile")


def estimate(train):
    indices, x = risk.features(train)
    actual = [risk.actual(train[i]) for i in indices]
    high = np.array([a["high"] for a in actual])
    known = np.array([a["risk"] is not None for a in actual])
    subset = ~high & known
    severe = np.array([a["severe"] for a in actual])
    return dict(
        block=risk.logistic(x, high),
        conditional=risk.logistic(x[subset], severe[subset]),
        n=len(x),
        open_known=int(subset.sum()),
        high=int(high.sum()),
        severe_open=int(severe[subset].sum()),
    ), x


def predict(x, train_x, model, baseline):
    if not len(x) or not len(train_x) or not np.isfinite(x).all() or not np.isfinite(train_x).all():
        raise ValueError("Invalid camera rows")
    p = risk.scores(x, model["block"])["screen"]
    q = risk.scores(x, model["conditional"])["screen"]
    simple = risk.scores(x, baseline)
    simple["one_stage"] = simple.pop("screen")
    percentiles = []
    for k in ("blocked_fraction", "visible_uncertainty"):
        reference = np.sort(train_x[:, inputs.NAMES.index(k)])
        percentiles.append(np.searchsorted(reference, simple[k], side="right") / len(reference))
    return dict(screen=p + (1 - p) * q, max_percentile=np.maximum(*percentiles), **simple)


def apply(train, test, seed, fold):
    # The original rule validates that the episode memberships are disjoint.
    reference, previous = risk.apply(train, test, seed, fold)
    model, x = estimate(train)
    selected, z = risk.features(test)
    names = [test[i]["name"] for i in selected]
    cuts = {k: risk.threshold(values) for k, values in predict(x, x, model, previous["model"]).items()}
    predictions = predict(z, x, model, previous["model"])
    withheld = int((predictions["screen"] > cuts["screen"]).sum())
    keep = {"base": np.ones(len(z), bool)}
    for k, v in predictions.items():
        keep[k] = v <= cuts[k]
        rank = risk.ordered(v, names)
        matched = np.ones(len(z), bool)
        matched[rank[:withheld]] = False
        keep[k + "_matched"] = matched
    result = [dict(row, keep=[], scores=None) for row in reference]
    for i, j in enumerate(selected):
        result[j].update(
            keep=[k for k, m in keep.items() if m[i]], scores={k: float(v[i]) for k, v in predictions.items()}
        )
        if ("one_stage" in result[j]["keep"]) != ("screen" in reference[j]["keep"]):
            raise ValueError("One-stage cutoff changed")
    return reference, result, dict(model, seed=seed, fold=fold, cuts=cuts)


def report(rows, *, validation=False):
    counts = risk.summary_table(rows)

    # Add the extra comparisons with the exact same episode draws.
    def selected(arm):
        return np.array([int(arm in r["keep"]) for r in rows])

    bad = np.array([bool(r["risk"]) for r in rows])
    new = selected("screen")
    changes = {}
    for k in CONTROLS:
        name = k + "_matched"
        if any(
            sum(name in r["keep"] for r in block) != sum("screen" in r["keep"] for r in block)
            for block in group_blocks(rows).values()
        ):
            raise ValueError("Unmatched screen coverage")
        changes[name + "/risk"] = (new - selected(name)) * bad
    paired = risk.interval_table(
        np.array([r["group"] for r in rows]), np.array([r["seed"] for r in rows]), changes
    )
    counts["comparisons"].update(paired)
    counts["criteria"].update(
        seeds=all(max(d["by_seed"].values()) < 0 for d in paired.values()),
        intervals=all(d["paired_95"][1] < 0 for d in paired.values()),
    )
    counts.update(descriptive_only=True, passes=None if validation else all(counts["criteria"].values()))
    return counts


def group_blocks(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["seed"], r["fold"]].append(r)
    return groups


def check(reference, record):
    if any(v != record[k] for k, v in reference.items() if k != "scores"):
        raise ValueError("Original report changed")
    a, b = reference["scores"], record["scores"]
    if a is None:
        if b is not None:
            raise ValueError("Unexpected reference score")
    elif b is None or a.keys() != b.keys() or any(abs(a[k] - b[k]) > 1.0e-8 for k in a):
        raise ValueError("Original score changed")


def study(runs):
    manifest = runs / "reporting.json"
    ref = json.loads(manifest.read_bytes())
    earlier = runs / "reporting.jsonl"
    proof = runs / "report-bounds.json"
    verified = json.loads(proof.read_bytes())
    if (
        ref["scores"] != sha256_file(earlier)
        or ref["source"] != sha256_file(Path(risk.__file__))
        or verified["source"] != sha256_file(Path(bounds.__file__))
        or verified["screen"] != sha256_file(manifest)
        or ref["runtime_eligible"] is not False
        or ref["final_test_used"] is not False
    ):
        raise ValueError("Wrong reference files")
    partition = {"cv": [], "validation": []}
    records = iter(map(json.loads, earlier.read_bytes().splitlines()))
    original = defaultdict(list)
    for r in records:
        original[r.pop("partition")].append(r)
    fits = []
    observations = defaultdict(list)
    for seed in folds.SEEDS:
        groups = {}
        for j in [None, *range(len(nested.PAIRS))]:
            path = inputs.single_run(runs, seed, j)
            if sha256_file(path) != ref["input_hashes"][path.name]:
                raise ValueError("Training summaries changed")
            raw = json.loads(path.read_bytes())
            if raw["seed"] != seed or raw["pair"] != j or raw["versions"] != inputs.versions():
                raise ValueError("Unknown source or split")
            groups[j] = {b["fold"]: b["frames"] for b in raw["groups"]}
        path = runs / f"area-{seed}.json"
        if sha256_file(path) != verified["bounds"][path.name]:
            raise ValueError("Changed label bounds")
        support = {
            w["name"]: w["area"] for rows in json.loads(path.read_bytes())["frames"].values() for w in rows
        }
        for i, test in groups[None].items():
            train = []
            for j in range(folds.FOLDS):
                if j != i:
                    pair = None if i is None else nested.PAIRS.index(tuple(sorted((i, j))))
                    train.extend(groups[pair][j])
            part = "validation" if i is None else "cv"
            before, result, info = apply(train, test, seed, i)
            fits.append(info)
            for old, cur, f in zip(before, result, test, strict=True):
                check(old, original[part][len(partition[part])])
                partition[part].append(cur)
                c = f["camera"]
                if "base" in cur["keep"]:
                    observations[part, cur["name"]].append(
                        (support[cur["name"]], (c["cloud"], c["support"] - c["blocked"]), cur["keep"])
                    )
    blocks = defaultdict(list)
    for (part, _), items in observations.items():
        a = items[0][0]
        if any(b["counts"] != a["counts"] or b["support"] != a["support"] for b, _, _ in items):
            raise ValueError("Different labels per predictor")
        flags = bounds.outcomes(a["counts"], a["support"], [pred for _, pred, _ in items])
        blocks[part].append((flags, [keep for _, _, keep in items]))
    reports = {}
    for k, rows in partition.items():
        if len(rows) != len(original[k]) or len(rows) != ref["reports"][k]["cases"]:
            raise ValueError("Incomplete outcomes")
        reports[k] = report(rows, validation=k == "validation")
        reports[k]["camera_bounds"] = bounds.score(
            blocks[k], ["screen", "base", *(a + "_matched" for a in CONTROLS)]
        )
    return dict(
        source=sha256_file(Path(__file__)),
        bounds=sha256_file(proof),
        fits=fits,
        reports=reports,
        runtime_eligible=False,
        final_test_used=False,
        retrospective=True,
    ), partition


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, required=True)
    runs = cli.parse_args().runs
    result, rows = study(runs)
    path = runs / "conditional.jsonl"
    with path.open("x") as stream:
        for part, sub in rows.items():
            for r in sub:
                print(
                    json.dumps(dict(partition=part, **r), allow_nan=False, separators=(",", ":")), file=stream
                )
    with (runs / "conditional.json").open("x") as stream:
        json.dump(dict(result, scores=sha256_file(path)), stream, indent=2, allow_nan=False)
        stream.write("\n")
