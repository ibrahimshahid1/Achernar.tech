"""Identify the change in cloud-fraction error despite missing producer labels.

The unit of weighting is an observing episode. Every model of one image
shares one unknown truth. The bounds describe label uncertainty only.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_area_bounds as area
from ml.eval import coc_camera_fractions as camera
from ml.eval import coc_replay as replay
from ml.train import coc_folds as folds

SENSITIVITY = (5, 10, 20)


def nearest(x, clear, cloud, size):
    """Attainable fractions directly below and above a rational breakpoint.

    The final visible count d can be anything from known clear + cloud to
    size (all pixels except known obstructions). For fixed d the integer
    cloud count ranges from cloud to d - clear inclusive. Exact multiples
    of the breakpoint avoid enumerating the other denominators.
    """
    low, high = Fraction(cloud, size), 1 - Fraction(clear, size)
    if x <= low:
        return {low}
    if x >= high:
        return {high}
    a, b = x.numerator, x.denominator
    k = size // b
    if k * a >= cloud and k * (b - a) >= clear:
        return {x}
    if b > 100 * 512**2:
        raise ValueError("Unbounded breakpoint")
    d = np.arange(clear + cloud, size + 1, dtype=np.int64)
    # Use integer comparisons for ties, including around a sensitivity
    # endpoint. All possible cross products fit within signed int64.
    result = set()
    for below in [True, False]:
        if below:
            n = np.minimum((d * a) // b, d - clear)
            valid = n >= cloud
        else:
            n = np.maximum((d * a + b - 1) // b, cloud)
            valid = n <= d - clear
        v, u = n[valid], d[valid]
        # Distinct fractions differ by at least 1/size**2 > 1e-11.
        i = (np.argmax if below else np.argmin)(v / u)
        violation = v * u[i] > v[i] * u if below else v * u[i] < v[i] * u
        if violation.any():
            raise ArithmeticError("Incorrect rational neighbor")
        result.add(Fraction(int(v[i]), int(u[i])))
    return result


def identify(counts, support, predictions, weights):
    """Return sharp extrema in percentage points, scaled by the image's weights.

    Predictions contain (current cloudy, temporal cloudy, visible) counts.
    Weighted differences of absolute errors are piecewise linear in truth.
    Check the two nearest attainable fractions at each knot and boundary.
    """
    area.bounds(counts, support)
    clear, cloud, blocked = counts
    if (
        not clear + cloud
        or support > 512**2
        or not 0 < len(predictions) <= 3
        or len(predictions) != len(weights)
        or not np.isfinite(weights).all()
        or min(weights) <= 0
        or any(
            any(type(z) is not int for z in (a, b, n))
            or not 0 <= min(a, b) <= max(a, b) <= n <= 128**2
            or n == 0
            for a, b, n in predictions
        )
    ):
        raise ValueError("Unusable comparison")
    known = Fraction(cloud, cloud + clear)
    size = support - blocked
    lo, hi = Fraction(cloud, size), 1 - Fraction(clear, size)
    candidates = {known, lo, hi}
    for a, b, n in predictions:
        for ratio in (Fraction(a, n), Fraction(b, n)):
            candidates.update(nearest(ratio, clear, cloud, size))
    for r in SENSITIVITY:
        for v in (-r, r):
            candidates.update(nearest(known + Fraction(v, 100), clear, cloud, size))

    def loss(q):
        return math.fsum(
            100 * w * (abs(float(q) - b / n) - abs(float(q) - a / n))
            for (a, b, n), w in zip(predictions, weights, strict=True)
        )

    values = {x: loss(x) for x in candidates}

    def extrema(limit):
        keep = [v for x, v in values.items() if abs(x - known) <= limit]
        return [min(keep), max(keep)]

    return dict(
        free=extrema(1), same=values[known], scenarios={str(r): extrema(Fraction(r, 100)) for r in SENSITIVITY}
    )


def weights(rows):
    """Average frames within seed and episode, then seeds, then episodes."""
    by_seed = Counter((r["group"], r["seed"]) for r in rows)
    by_episode = Counter(k[0] for k in by_seed)
    return {(g, s): 1.0 / (n * by_episode[g] * len(by_episode)) for (g, s), n in by_seed.items()}


def episode_check(details):
    """Sensitivity of the *endpoints*, distinct from variation in the missing labels."""
    groups = defaultdict(lambda: np.zeros(2))
    for r in details:
        groups[r["group"]] += r["free"]
    n = len(groups)
    if n < 2:
        return None
    # Every image already has its 1/n weight. Undo that factor before
    # repeating or omitting an entire observing episode.
    pairs = np.stack([groups[k] for k in sorted(groups)]) * n
    other = (pairs.sum(0) - pairs) / (n - 1)
    boot = np.random.default_rng(109).integers(n, size=(10000, n))
    return dict(
        always_better=int((pairs[:, 1] < -1e-10).sum()),
        always_worse=int((pairs[:, 0] > 1e-10).sum()),
        leave_one_out_min=other.min(0).tolist(),
        leave_one_out_max=other.max(0).tolist(),
        endpoint_percentiles=np.quantile(pairs[boot].mean(1), [0.025, 0.975], axis=0).T.tolist(),
    )


def interval_summary(rows):
    if not rows:
        return None
    scale = weights(rows)
    images = defaultdict(list)
    for r in rows:
        images[r["name"]].append(r)
    results = []
    for name, samples in images.items():
        first = samples[0]
        counts, n, group = first["counts"], first["support"], first["group"]
        if len({v["seed"] for v in samples}) != len(samples) or any(
            (v["counts"], v["support"], v["group"]) != (counts, n, group) for v in samples
        ):
            raise ValueError("Conflicting labels")
        x = [r["camera"] for r in samples]
        w = [scale[group, r["seed"]] for r in samples]
        result = identify(counts, n, x, w)
        results.append(
            dict(
                name=name,
                group=group,
                missing=n - sum(counts),
                seeds=len(w),
                gain=result["free"][1] - result["free"][0],
                **result,
            )
        )

    def combine(pairs):
        return [math.fsum(items) for items in zip(*pairs, strict=True)]

    return dict(
        episodes=len({r["group"] for r in rows}),
        images=len(images),
        cases=len(rows),
        free=combine([r["free"] for r in results]),
        same=math.fsum(r["same"] for r in results),
        robustness=episode_check(results),
        scenarios={str(r): combine([i["scenarios"][str(r)] for i in results]) for r in SENSITIVITY},
        detail=results,
    )


def priorities(summary, target=2.0):
    """Optimal order by width removed per fully annotated image, with equal image costs."""
    if not np.isfinite(target) or target < 0:
        raise ValueError("Invalid width target")
    remaining = summary["free"][1] - summary["free"][0]
    ordered = sorted(summary["detail"], key=lambda r: (-r["gain"], r["name"]))
    if not math.isclose(remaining, math.fsum(v["gain"] for v in ordered), abs_tol=1e-10):
        raise ValueError("Inconsistent identification width")
    result = []
    for r in ordered:
        if remaining <= target + 1.0e-12:
            break
        remaining -= r["gain"]
        result.append(
            dict(
                name=r["name"],
                group=r["group"],
                missing=r["missing"],
                width_removed=r["gain"],
                remaining=max(0.0, remaining),
            )
        )
    return dict(
        target=target,
        images=len(result),
        episodes=len({r["group"] for r in result}),
        missing=sum(r["missing"] for r in result),
        order=result,
    )


def covered(rows):
    """Compare estimates on matching annotated area, also with whole camera predictions."""
    available = [r for r in rows if r["labelled"][2] > 0]
    scale = weights(available)
    groups = sorted({r["group"] for r in available})
    if not groups:
        return None
    by_group = defaultdict(lambda: np.zeros((2, 2)))
    for r in available:
        sky, cloud, _ = r["counts"]
        for j, key in enumerate(("labelled", "camera")):
            a, b, n = r[key]
            err = np.abs(np.array([a, b]) / n - cloud / (sky + cloud))
            by_group[r["group"]][j] += 100 * scale[r["group"], r["seed"]] * len(groups) * err
    x = np.stack([by_group[g] for g in groups])
    draw = np.random.default_rng(109).integers(len(groups), size=(10000, len(groups)))

    def stats(values):
        d = values[:, 1] - values[:, 0]
        return dict(
            current=float(values[:, 0].mean()),
            temporal=float(values[:, 1].mean()),
            difference=float(d.mean()),
            paired_95=np.quantile(d[draw].mean(1), [0.025, 0.975]).tolist(),
        )

    return dict(
        episodes=len(groups),
        images=len({r["name"] for r in available}),
        cases=len(available),
        matched=stats(x[:, 0]),
        whole_vs_partial_proxy=stats(x[:, 1]),
    )


def counts(view):
    fields = ("current", "temporal", "visible", "support")
    a, b, n, total = (view[k] for k in fields)
    if (
        any(type(x) is not int for x in (a, b, n, total))
        or not 0 <= min(a, b) <= max(a, b) <= n <= total <= 512**2
    ):
        raise ValueError("Malformed fractions")
    return a, b, n


def analyze(part, rows):
    keep = []
    exclusions = Counter()
    for seed, results in rows.items():
        for r in results:
            view = r["view"]
            if view is None:
                exclusions["missing_geometry"] += 1
                continue
            active = counts(view["camera"])
            annotated = counts(view["labelled"])
            n = view["camera"]["support"]
            if (
                not 0 < n <= 128**2
                or view["labelled"]["support"] != sum(r["counts"])
                or any(covered > 16 * all_count for covered, all_count in zip(annotated, active, strict=True))
            ):
                raise ValueError("Inconsistent partial counts")
            proof = area.bounds(r["counts"], 16 * n)
            if 10 * active[2] < 7 * n:
                exclusions["camera_declined"] += 1
            elif not sum(r["counts"][:2]):
                exclusions["no_confirmed_visible_sky"] += 1
            else:
                keep.append(
                    dict(
                        seed=seed,
                        name=r["name"],
                        group=r["group"],
                        counts=r["counts"],
                        gate=proof["gate"],
                        camera=active,
                        labelled=annotated,
                        support=16 * n,
                    )
                )
    expected = 645 if part == "cv" else 150
    if len(keep) + sum(exclusions.values()) != expected * len(folds.SEEDS) or not keep:
        raise ValueError("Missing camera estimates")
    main = interval_summary(keep)
    strata = {}
    for label in ("high", "low", "ambiguous"):
        eligible = [r for r in keep if r["gate"] == label]
        table = interval_summary(eligible)
        if table:
            table.pop("detail")
            table["by_seed"] = {
                seed: interval_summary([q for q in eligible if q["seed"] == seed])["free"]
                for seed in sorted({q["seed"] for q in eligible})
            }
        strata[label] = table
    return dict(
        exclusions=exclusions,
        primary=main,
        by_gate=strata,
        covered=covered(keep),
        priorities=priorities(main) if part == "cv" else None,
    )


def study(runs):
    evidence = {}
    results = {"cv": {}, "validation": {}}
    for seed in folds.SEEDS:
        raw = replay.load_receipt(runs, "camera", seed, camera.sources())
        reference = camera.references(runs, seed)
        roster = json.loads((runs / f"area-{seed}.json").read_bytes())["frames"]
        path = runs / "camera" / f"{seed}.json"
        evidence[path.name] = sha256_file(path)
        for part, d in results.items():
            items = raw[part]
            if [r["name"] for r in items] != [r["name"] for r in roster[part]]:
                raise ValueError("Wrong camera partition or order")
            for r in items:
                old, a = reference.pop(r["name"])
                camera.validate(old, r["view"], a)
                if (
                    old["group"] != r["group"]
                    or old["age"] != r["age"]
                    or (a["counts"] if a else None) != r["counts"]
                ):
                    raise ValueError("Changed labels or image order")
            d[seed] = items
        if reference:
            raise ValueError("Incomplete camera reports")
    if any(
        any([r["name"] for r in rows] != [r["name"] for r in d[folds.SEEDS[0]]] for rows in d.values())
        for d in results.values()
    ):
        raise ValueError("Mismatched orders")
    return dict(
        dev_only=True,
        runtime_eligible=False,
        final_test_used=False,
        source=sha256_file(Path(__file__)),
        receipts=evidence,
        units="Change in absolute error, temporal minus current, percentage points",
        reports={part: analyze(part, d) for part, d in results.items()},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, required=True)
    runs = cli.parse_args().runs
    result = study(runs)
    with (runs / "camera-bounds.json").open("x") as out:
        json.dump(result, out, allow_nan=False, indent=2)
        out.write("\n")
