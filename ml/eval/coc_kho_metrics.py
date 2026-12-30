"""Paired, image-level KHOnet diagnostics for frozen cloud fractions."""
from __future__ import annotations

from datetime import datetime
from numbers import Real
import re

import numpy as np


FILENAME = re.compile(r"LYR-Sony-([0-9]{8}_[0-9]{6})\.jpg")
STRATA = ("NoAurora", "Aurora")
LABELS = {f"{kind}{stratum}" for kind in ("Clear", "Cloudy") for stratum in STRATA}
REFERENCE_METHODS = ("original", "current")
MAJORITY = 0.5
BOOTSTRAP_DRAWS = 1000
BOOTSTRAP_SEED = 123


def _validated_arrays(rows):
    if not isinstance(rows, list):
        raise ValueError("Expected a list of KHOnet rows")

    names = REFERENCE_METHODS
    records = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Expected a KHOnet row object")
        sample_id = row.get("id")
        match = FILENAME.fullmatch(sample_id) if isinstance(sample_id, str) else None
        if match is None:
            raise ValueError(f"Invalid KHOnet filename: {sample_id!r}")
        stamp = match.group(1)
        try:
            datetime.strptime(stamp, "%Y%m%d_%H%M%S")
        except ValueError as exc:
            raise ValueError(f"Invalid timestamp in KHOnet filename {sample_id}") from exc
        if sample_id in records:
            raise ValueError(f"Duplicate KHOnet filename: {sample_id}")

        label = row.get("label")
        if not isinstance(label, str) or label not in LABELS:
            raise ValueError(f"Invalid KHOnet label for {sample_id}: {label!r}")
        scores = row.get("scores")
        if not isinstance(scores, dict) or not set(REFERENCE_METHODS) <= scores.keys():
            raise ValueError(f"Missing original or current scores for {sample_id}")
        if not records:
            if any(not isinstance(name, str) or not name.strip() for name in scores):
                raise ValueError("Score method names must be nonblank strings")
            names = (*REFERENCE_METHODS, *sorted(scores.keys() - set(REFERENCE_METHODS)))
        if scores.keys() != set(names):
            raise ValueError(f"Inconsistent score methods for {sample_id}; use None for missing scores")
        for name, score in scores.items():
            if score is not None and (
                isinstance(score, bool) or not isinstance(score, Real) or not 0 <= score <= 1
            ):
                raise ValueError(f"Invalid cloud fraction for {sample_id}, {name}: {score!r}")
        records[sample_id] = (stamp[:8], label, [scores[name] for name in names])

    ordered = [records[sample_id] for sample_id in sorted(records)]
    dates = np.array([date for date, _, _ in ordered], dtype="U8")
    labels = np.array([label for _, label, _ in ordered], dtype="U14")
    values = np.array([scores for _, _, scores in ordered], dtype=float).reshape(-1, len(names))
    return names, dates, labels, values


def _coverage_counts(names, dates, finite):
    common = finite.all(axis=1)
    n = len(dates)
    return {
        "total": n,
        "dates": int(np.unique(dates).size),
        "common_finite": int(common.sum()),
        "common_finite_dates": int(np.unique(dates[common]).size),
        "all_missing": int((~finite.any(axis=1)).sum()),
        "by_method": {
            name: {"finite": int(count), "missing": n - int(count)}
            for name, count in zip(names, finite.sum(axis=0))
        },
    }


def _coverage(names, dates, cloudy, finite):
    return {
        **_coverage_counts(names, dates, finite),
        "by_class": {
            "clear": _coverage_counts(names, dates[~cloudy], finite[~cloudy]),
            "cloudy": _coverage_counts(names, dates[cloudy], finite[cloudy]),
        },
    }


def _rank_groups(scores, cloudy):
    levels, groups = np.unique(scores, return_inverse=True)
    return groups[~cloudy], groups[cloudy], levels.size


def _auc(rank_groups, clear_weights=None, cloudy_weights=None):
    clear_groups, cloudy_groups, n_levels = rank_groups
    clear = np.bincount(clear_groups, weights=clear_weights, minlength=n_levels)
    cloudy = np.bincount(cloudy_groups, weights=cloudy_weights, minlength=n_levels)
    pairs = float(clear.sum()) * float(cloudy.sum())
    if pairs == 0:
        return None
    # A cloudy image wins against every lower clear score and half of ties.
    return float(np.sum(cloudy * (np.cumsum(clear) - 0.5 * clear)) / pairs)


def _metrics(scores, cloudy, rank_groups):
    positives = scores > MAJORITY
    tp = int((positives & cloudy).sum())
    fp = int((positives & ~cloudy).sum())
    tn = int((~positives & ~cloudy).sum())
    fn = int((~positives & cloudy).sum())
    sensitivity = tp / (tp + fn) if tp + fn else None
    specificity = tn / (tn + fp) if tn + fp else None
    return {
        "auc": _auc(rank_groups),
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "sensitivity": sensitivity,
        "specificity": specificity,
        "balanced_accuracy": (sensitivity + specificity) / 2 if tp + fn and tn + fp else None,
        "class_medians": {
            "clear": float(np.median(scores[~cloudy])) if tn + fp else None,
            "cloudy": float(np.median(scores[cloudy])) if tp + fn else None,
        },
    }


def _bootstrap(dates, cloudy, original, current):
    # Both methods receive the same whole-date sampling weights in each draw.
    unique_dates, date_indices = np.unique(dates, return_inverse=True)
    clear_dates = date_indices[~cloudy]
    cloudy_dates = date_indices[cloudy]
    counts = {"clear": int(np.unique(clear_dates).size), "cloudy": int(np.unique(cloudy_dates).size)}
    result = {
        "level": 0.95,
        "seed": BOOTSTRAP_SEED,
        "dates": int(unique_dates.size),
        "dates_by_class": counts,
        "requested_draws": BOOTSTRAP_DRAWS,
        "attempted_draws": 0,
        "valid_draws": 0,
        "interval": None,
        "reason": None,
    }
    if min(counts.values()) < 2:
        result["reason"] = "Fewer than two paired filename dates for at least one class"
        return result

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n_dates = unique_dates.size
    deltas = []
    for _ in range(BOOTSTRAP_DRAWS):
        weights = np.bincount(rng.integers(n_dates, size=n_dates), minlength=n_dates)
        clear_weights = weights[clear_dates]
        cloudy_weights = weights[cloudy_dates]
        if clear_weights.any() and cloudy_weights.any():
            deltas.append(_auc(current, clear_weights, cloudy_weights)
                          - _auc(original, clear_weights, cloudy_weights))
    result["attempted_draws"] = BOOTSTRAP_DRAWS
    result["valid_draws"] = len(deltas)
    if deltas:
        result["interval"] = np.percentile(deltas, [2.5, 97.5]).tolist()
    else:
        result["reason"] = "No bootstrap sample contained both classes"
    return result


def summarize(rows: list[dict]) -> dict:
    """Summarize the fixed methods on common finite rows within each stratum.

    Each score is the cloud fraction before reporting guards, or None when
    the method found no visible pixels. Duplicate IDs and invalid data raise
    ValueError. Per-year counts include all supplied rows within that stratum.
    """
    names, dates, labels, values = _validated_arrays(rows)
    finite = np.isfinite(values)
    strata = {}
    for stratum in STRATA:
        in_stratum = np.isin(labels, [f"Clear{stratum}", f"Cloudy{stratum}"])
        stratum_dates = dates[in_stratum]
        cloudy = labels[in_stratum] == f"Cloudy{stratum}"
        available = finite[in_stratum]
        common = available.all(axis=1)
        paired_cloudy = cloudy[common]
        paired_values = values[in_stratum][common]
        years = np.array([date[:4] for date in stratum_dates], dtype="U4")
        by_year = {}
        for year in sorted(set(years.tolist())):
            in_year = years == year
            by_year[year] = _coverage(names, stratum_dates[in_year], cloudy[in_year], available[in_year])

        ranks = [_rank_groups(scores, paired_cloudy) for scores in paired_values.T]
        methods = {
            name: _metrics(scores, paired_cloudy, rank_groups)
            for name, scores, rank_groups in zip(names, paired_values.T, ranks)
        }
        original_auc, current_auc = (methods[name]["auc"] for name in REFERENCE_METHODS)
        delta = None if original_auc is None or current_auc is None else current_auc - original_auc
        strata[stratum] = {
            "coverage": _coverage(names, stratum_dates, cloudy, available),
            "by_year": by_year,
            "methods": methods,
            "auc_delta_current_minus_original": delta,
            "auc_delta_bootstrap": _bootstrap(stratum_dates[common], paired_cloudy, *ranks[:2]),
        }
    return {
        "primary_stratum": "NoAurora",
        "secondary_stratum": "Aurora",
        "score_definition": "Cloud fraction over visible pixels before reporting guards",
        "majority_cloud": {"threshold": MAJORITY, "comparison": ">"},
        "paired_cohort": "Images with finite scores from every method in the stratum",
        "bootstrap_definition": (
            "Paired percentile interval resampling filename dates with replacement and using draws with both "
            "classes. Filename dates may share observing conditions, so date grouping does not imply independence."
        ),
        "strata": strata,
    }
