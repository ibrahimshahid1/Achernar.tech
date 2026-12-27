"""Nested cross-fitting and abstention accounting for public cloud diagnostics.

Report every observation, including withheld or geometrically unsupported
views. Ranked comparisons using a test block are descriptive, never a
decision policy. All thresholds for individual reporting are set within
the corresponding training episodes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_e8 as e8
from ml.eval import coc_e8_summary as summary
from ml.eval import coc_risk_inputs as inputs
from ml.train import coc_folds as folds
from ml.train import coc_nested as nested

CONTROL = ("blocked_fraction", "fraction_difference", "visible_uncertainty")
REGULARIZATION = 0.05
BUDGETS = (5, 10, 20)


def target(counts):
    """Events on the native annotation support. Used only for training and scoring."""
    matrix = np.asarray(counts)
    if matrix.shape != (9,) or matrix.dtype.kind not in "iu" or matrix.max() > 512**2 or matrix.min() < 0:
        raise ValueError("Malformed native target")
    matrix = matrix.astype(np.int64).reshape(3, 3)
    total = int(matrix.sum())
    if not 0 < total <= 512**2:
        raise ValueError("Invalid native support")
    truth, prediction = matrix.sum(1), matrix.sum(0)
    human_open, model_open = int(truth[:2].sum()), int(prediction[:2].sum())
    high = bool(10 * truth[2] > 3 * total)
    delta = None
    severe = False
    if human_open and model_open:
        diff = int(prediction[1]) * human_open - int(truth[1]) * model_open
        delta = 100 * diff / (human_open * model_open)
        severe = 4 * abs(diff) > human_open * model_open
    return dict(
        high=high,
        severe=severe,
        # A camera mask can admit a frame whose annotated subregion the
        # model blocked in its entirety. That error is unmeasurable.
        risk=(high or severe) if high or model_open else None,
        native_error=delta,
        native_open=bool(10 * prediction[2] <= 3 * total),
        truth_cloud=float(truth[1] / human_open) if human_open else None,
    )


def predictors(view):
    """Validate a camera-only summary. Reject unsupported coverage before the second gate."""
    if view is None:
        return None
    n, b, c = view["support"], view["blocked"], view["cloud"]
    if (
        type(n) is not int
        or type(b) is not int
        or not 0 < n <= 128**2
        or not 0 <= b <= n
        or (n == b and (c is not None or view["features"] is not None))
    ):
        raise ValueError("Invalid camera area")
    if n == b:
        return None
    features = view["features"]
    if (
        type(c) is not int
        or not 0 <= c <= n - b
        or not isinstance(features, dict)
        or set(features) != set(inputs.NAMES)
        or features["blocked_fraction"] != b / n
        or features["cloud_fraction"] != c / (n - b)
    ):
        raise ValueError("Inconsistent camera predictions")
    values = np.array([features[k] for k in inputs.NAMES], dtype=float)
    if (
        not np.isfinite(values).all()
        or values[-1] < -1.001
        or np.any(values[:-1] < 0)
        or np.max(values) > 1.001
    ):
        raise ValueError("Invalid risk summary")
    return values if 10 * b <= 3 * n else None


def logistic(x, y):
    """Fixed ridge penalty on standardized features. Do not penalize the intercept."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if (
        x.ndim != 2
        or not min(x.shape)
        or y.shape != (len(x),)
        or not np.isfinite(x).all()
        or set(y) != {0.0, 1.0}
    ):
        raise ValueError("Risk fit requires finite features and both event types")
    center = x.mean(0)
    scale = x.std(0)
    scale[scale < 1.0e-8] = 1.0
    z = np.column_stack([np.ones(len(x)), (x - center) / scale])
    beta = np.zeros(z.shape[1])
    penalty = np.full(len(beta), REGULARIZATION)
    penalty[0] = 0.0

    def objective(b):
        s = z @ b
        return np.mean(np.logaddexp(0.0, s) - y * s) + 0.5 * penalty @ (b * b)

    for _ in range(80):
        p = np.exp(-np.logaddexp(0.0, -(z @ beta)))
        gradient = z.T @ (p - y) / len(x) + penalty * beta
        if abs(gradient).max() < 1.0e-8:
            return dict(
                center=center.tolist(),
                scale=scale.tolist(),
                coef=beta.tolist(),
                loss=float(objective(beta)),
                gradient=float(abs(gradient).max()),
            )
        curvature = z.T @ (z * (p * (1.0 - p))[:, None]) / len(x) + np.diag(penalty)
        step = np.linalg.solve(curvature, gradient)
        for i in range(20):
            updated = beta - step * 2.0**-i
            if objective(updated) <= objective(beta) + 1.0e-13:
                beta = updated
                break
        else:
            raise ValueError("Risk fit failed to descend")
    raise ValueError("Risk fit did not converge")


def scores(x, model):
    z = (x - model["center"]) / model["scale"]
    logit = model["coef"][0] + z @ model["coef"][1:]
    result = dict(screen=np.exp(-np.logaddexp(0.0, -logit)))
    return {**result, **{k: x[:, inputs.NAMES.index(k)] for k in CONTROL}}


def ordered(values, names):
    """Largest score first. Only tied values use a deterministic, label-free order."""
    if len(names) != len(values) or len(names) != len(set(names)) or not np.isfinite(values).all():
        raise ValueError("Incomplete ranking")
    return np.lexsort(([hashlib.sha256(n.encode()).hexdigest() for n in names], -np.asarray(values)))


def threshold(values, percent=10):
    """Treat exact cutoff ties conservatively, never split them in the prospective rule."""
    a = np.sort(np.asarray(values))
    n = len(a) * percent // 100
    if not 0 < n < len(a) or not np.isfinite(a).all():
        raise ValueError("Insufficient training tail")
    return float(a[-n - 1])


def features(rows):
    indices = []
    x = []
    for j, row in enumerate(rows):
        data = predictors(row["camera"])
        if data is not None:
            indices.append(j)
            x.append(data)
    if not indices:
        raise ValueError("No reportable camera views")
    return np.asarray(indices), np.stack(x)


def actual(row):
    return target(row["counts"][inputs.REFERENCES[-1]])


def decisions(train, test):
    """Fit within one outer training partition. Never examine any held-out targets."""
    groups = {r["group"] for r in train}
    if groups & {r["group"] for r in test} or len({r["name"] for r in train + test}) != len(train) + len(test):
        raise ValueError("Overlapping or repeated risk targets")
    fit, x = features(train)
    events = [actual(train[i])["risk"] for i in fit]
    known = np.array([k is not None for k in events])
    y = np.asarray([k for k in events if k is not None])
    model = logistic(x[known], y)
    # Fit the abstention budget on the whole camera-admitted set, even
    # where the native support could not provide a training target.
    cut = {k: threshold(g) for k, g in scores(x, model).items()}
    selected, xt = features(test)
    prediction = scores(xt, model)
    ids = [test[i]["name"] for i in selected]
    admitted = {"base": np.ones(len(xt), dtype=bool)}
    withheld = prediction["screen"] > cut["screen"]
    for k, v in prediction.items():
        admitted[k] = v <= cut[k]
        rank = ordered(v, ids)
        for level in ("matched", *BUDGETS):
            n = int(withheld.sum()) if level == "matched" else len(xt) * level // 100
            key = f"{k}_{level}"
            mask = np.ones(len(xt), dtype=bool)
            mask[rank[:n]] = False
            admitted[key] = mask
    if not np.array_equal(admitted["screen"], admitted["screen_matched"]):
        raise ValueError("Risk threshold and ranking disagree")
    report = [dict(name=r["name"], group=r["group"], scores=None, keep=[]) for r in test]
    for i, j in enumerate(selected):
        report[j].update(
            scores={k: float(v[i]) for k, v in prediction.items()},
            keep=[k for k, v in admitted.items() if v[i]],
        )
    record = dict(
        fit_groups=sorted(groups),
        fit_admitted=len(fit),
        fit_undefined=int((~known).sum()),
        fit_events=int(y.sum()),
        model=model,
        cut=cut,
        base=len(selected),
        extra_withheld=int(withheld.sum()),
    )
    return report, record


def apply(train, test, seed, fold):
    reports, record = decisions(train, test)
    for r, row in zip(reports, test, strict=True):
        claim = actual(row)
        # A distance from an annotated subregion to the camera prediction
        # includes the area mismatch. Keep it separate from native error.
        f = row["camera"]
        proxy = None
        if r["scores"] is not None and claim["truth_cloud"] is not None:
            proxy = 100 * (f["features"]["cloud_fraction"] - claim["truth_cloud"])
        r.update(seed=seed, fold=fold, geometry=row["mask"], camera_error_proxy=proxy, **claim)
    return reports, dict(record, seed=seed, fold=fold)


def check_input(human, runs, seed, pair, plan, roster, history, mask_sha):
    path = inputs.single_run(runs, seed, pair)
    source_hash = sha256_file(path)
    data = json.loads(path.read_bytes())
    versions = inputs.versions()
    if (
        data.get("versions") != versions
        or data.get("seed") != seed
        or data.get("pair") != pair
        or data.get("plan") != e8.PLAN_SHA
        or data.get("manifest") != e8.MANIFEST_SHA
        or data.get("masks") != inputs.area.MASKS_SHA
        or data.get("geometry") != mask_sha
        or data.get("runtime_eligible") is not False
        or data.get("final_test_used") is not False
    ):
        raise ValueError("Wrong risk input provenance")
    groups = data["groups"]
    expected = list(range(folds.FOLDS)) + [None] if pair is None else list(nested.PAIRS[pair])
    if [g["fold"] for g in groups] != expected:
        raise ValueError("Unexpected nested evaluation fold")
    reference = None
    if pair is not None:
        split = nested.inner_split(roster, plan, nested.PAIRS[pair])
        _, _, checkpoint = nested.load(runs, seed, split)
    result = {}
    for g in groups:
        f = g["fold"]
        if pair is None:
            folder = inputs.replay.trial_folders(runs, seed)[-1 if f is None else f]
            reference = sha256_file(folder / "trial.json")
            checkpoint = (
                summary.E4_COSINE[seed]
                if f is None
                else e8.fold_model(runs, folds.partition(human, f), seed)[2]
            )
            controls, _ = inputs.replay.load_controls(folder, seed, f, checkpoint, nested.HEADS)
        if g["reference"] != reference or g["checkpoint"] != checkpoint:
            raise ValueError("Wrong base model")
        targets = (
            [r for r in roster if plan[r["split_group"]] == f]
            if f is not None
            else e8.validate_assets(human).records
        )
        rows = g["frames"]
        for j, (row, original) in enumerate(zip(rows, targets, strict=True)):
            name = original["sample_id"]
            expected_age = (history[name] or {}).get("seconds", 0)
            if (row["name"], row["group"], row["era"], row["age"]) != (
                name,
                original["split_group"],
                original["camera_era"],
                expected_age,
            ):
                raise ValueError("Unexpected evaluation order, episode, era or history age")
            cm = summary.verify_counts(row, inputs.REFERENCES)
            if cm[0].reshape(3, 3).sum(-1).tolist() != [
                original["pixel_counts"][str(k)] for k in range(3)
            ] or (row["camera"] is None) != (row["mask"] is None):
                raise ValueError("Changed label or camera coverage")
            if pair is None:
                ref = controls["frames"][j]
                if ref["name"] != row["name"] or any(
                    ref["counts"][k] != row["counts"][k] for k in inputs.REFERENCES
                ):
                    raise ValueError("Changed E8 predictions")
        result[f] = rows
    return result, source_hash


def collect(human, source, database, runs):
    roster, plan, history = nested.context(human, source, database)
    assignments, masks = inputs.geometry(database, history)
    geometry = folds.fingerprint(assignments)
    reports = {"cv": [], "validation": []}
    models = defaultdict(list)
    hashes = {}
    for seed in folds.SEEDS:
        groups = {}
        for pair in [None, *range(len(nested.PAIRS))]:
            frames, sha = check_input(human, runs, seed, pair, plan, roster, history, geometry)
            hashes[inputs.single_run(runs, seed, pair).name] = sha
            for batch in frames.values():
                for row in batch:
                    key = assignments[row["name"]]
                    if row["mask"] != key or (
                        key is not None and row["camera"]["support"] != int(masks[key].sum())
                    ):
                        raise ValueError("Wrong area mask")
            groups[pair] = frames
        for part, holdout in [("cv", i) for i in range(folds.FOLDS)] + [("validation", None)]:
            train = []
            for j in range(folds.FOLDS):
                if j == holdout:
                    continue
                pair = None if holdout is None else nested.PAIRS.index(tuple(sorted((holdout, j))))
                train.extend(groups[pair][j])
            test = groups[None][holdout]
            if len(train) + (len(test) if holdout is not None else 0) != len(roster):
                raise ValueError("Wrong cross-fit population")
            scored, record = apply(train, test, seed, holdout)
            reports[part].extend(scored)
            models[part].append(record)
    return reports, models, hashes


def interval_table(episodes, seed, metrics):
    """Percentages per observation, jointly resampling all images and seeds in an episode."""
    _, ids = np.unique(episodes, return_inverse=True)
    n = ids.max() + 1
    # A shared episode draw keeps all candidates paired, even on unequal dates.
    draws = np.random.default_rng(992).integers(n, size=(10000, n))
    size = np.bincount(ids)
    denominator = size[draws].sum(1)
    result = {}
    for key, delta in metrics.items():
        per = np.bincount(ids, weights=delta)
        boot = 100.0 * per[draws].sum(1) / denominator
        result[key] = dict(
            net=int(delta.sum()),
            per_100=float(100.0 * delta.mean()),
            by_seed={s: int(delta[seed == s].sum()) for s in folds.SEEDS},
            paired_95=np.quantile(boot, [0.025, 0.975]).tolist(),
        )
    return result


def summary_table(rows):
    if not rows or any(n != len(folds.SEEDS) for n in Counter(r["name"] for r in rows).values()):
        raise ValueError("Incomplete seed population")

    def flags(k):
        return np.asarray([r[k] for r in rows])

    def count(m):
        return int(m.sum())

    high, severe = map(flags, ("high", "severe"))
    known = np.array([r["risk"] is not None for r in rows])
    risk = np.array([bool(r["risk"]) for r in rows])
    safe = known & ~risk
    seeds = flags("seed")
    episodes = flags("group")
    cases = len(rows)
    if (
        not np.array_equal(risk, high | severe)
        or set(seeds) != set(folds.SEEDS)
        or len(set((r["name"], r["seed"]) for r in rows)) != cases
    ):
        raise ValueError("Inconsistent event targets")
    defined = np.array([r["native_error"] is not None for r in rows])
    camera_proxy = np.array([abs(r["camera_error_proxy"] or 0.0) > 25 for r in rows])
    errors = np.array([abs(r["native_error"] or 0.0) for r in rows])
    arms = {}
    tests = {}
    for k in sorted({name for r in rows for name in r["keep"]}):
        tests[k] = np.asarray([k in r["keep"] for r in rows])
    base = tests["base"]
    tests["native_mask_reference"] = flags("native_open")
    tests["native_defined_reference"] = flags("native_open") & defined
    if not np.array_equal(tests["screen"], tests["screen_matched"]):
        raise ValueError("Mismatched comparisons")
    blocks = defaultdict(list)
    for j, r in enumerate(rows):
        blocks[r["fold"], r["seed"]].append(j)
    for key, x in tests.items():
        if not key.startswith("native_") and np.any(x & ~base):
            raise ValueError("Added a blocked frame")
        if key.endswith("_matched") and any(x[j].sum() != tests["screen"][j].sum() for j in blocks.values()):
            raise ValueError("Unmatched rejection budget")
        within = x & defined
        arms[key] = dict(
            reports=count(x),
            coverage=count(x) / cases,
            safe=count(x & safe),
            unknown=count(x & ~known),
            unsafe=count(x & risk),
            unsafe_per_100=100.0 * count(x & risk) / cases,
            unsafe_share=count(x & risk) / count(x & known) if (x & known).any() else None,
            high=count(x & high),
            low_severe=count(x & severe & ~high),
            severe=count(x & severe),
            safe_removed=count(base & safe & ~x),
            risk_removed=count(base & risk & ~x),
            camera_proxy_low_severe=count(x & camera_proxy & ~high),
            mae=float(errors[within].mean()) if within.any() else None,
        )
    screen = tests["screen"]
    delta = {}
    for ctrl in ("base", *(k + "_matched" for k in CONTROL)):
        d = screen.astype(int) - tests[ctrl].astype(int)
        for name, m in (("risk", risk), ("high", high), ("low_severe", severe & ~high), ("safe", safe)):
            delta[ctrl + "/" + name] = d * m
    intervals = interval_table(episodes, seeds, delta)
    matched = [intervals[k + "_matched/risk"] for k in CONTROL]
    checks = dict(
        scorable=not bool(np.any(base & ~known)),
        both_lower=all(intervals["base/" + k]["net"] < 0 for k in ("high", "low_severe")),
        within_budget=bool((base.sum() - screen.sum()) * 100 <= 15 * base.sum()),
        seeds=all(max(item["by_seed"].values()) < 0 for item in matched),
        intervals=all(item["paired_95"][1] < 0 for item in matched),
    )
    return dict(
        cases=cases,
        episodes=len(set(episodes)),
        unsupported_geometry=sum(r["geometry"] is None for r in rows),
        high=count(high),
        low_severe=count(~high & severe),
        events=count(risk),
        arms=arms,
        comparisons=intervals,
        criteria=checks,
        passes=all(checks.values()),
    )


def assess(human, source, database, runs):
    views, fits, hashes = collect(human, source, database, runs)
    reports = {k: summary_table(v) for k, v in views.items()}
    reports["validation"].update(passes=None, descriptive_only=True)
    reports["cv"]["descriptive_only"] = False
    path = runs / "reporting.jsonl"
    with path.open("x") as stream:
        for group, rows in views.items():
            for r in rows:
                print(
                    json.dumps(dict(partition=group, **r), allow_nan=False, separators=(",", ":")), file=stream
                )
    receipt = dict(
        runtime_eligible=False,
        final_test_used=False,
        source=sha256_file(Path(__file__)),
        scores=sha256_file(path),
        features=list(inputs.NAMES),
        input_hashes=hashes,
        penalty=REGULARIZATION,
        controls=CONTROL,
        budgets=BUDGETS,
        fits=fits,
        reports=reports,
    )
    with (runs / "reporting.json").open("x") as out:
        json.dump(receipt, out, indent=2, allow_nan=False)
        out.write("\n")
    for k, v in reports.items():
        print(k, v["criteria"], v["arms"]["screen"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("human", "source", "database", "runs"):
        cli.add_argument("--" + key, type=Path, required=True)
    assess(**vars(cli.parse_args()))
