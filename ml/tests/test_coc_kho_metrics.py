"""Synthetic checks for the frozen KHOnet diagnostic report."""
import json
from itertools import product

import numpy as np
import pytest

from ml.eval import coc_kho_metrics as metrics


def row(stamp, label, original, current, **other):
    return {
        "id": f"LYR-Sony-{stamp}.jpg",
        "label": label,
        "scores": {"original": original, "current": current, **other},
    }


def test_common_coverage_by_class_and_year_and_median():
    rows = [
        row("20190101_000000", "ClearNoAurora", 0.5, 0.1, extra=0.3),
        row("20190101_000001", "CloudyNoAurora", 0.5, 0.9, extra=0.4),
        row("20190101_000002", "ClearNoAurora", 0.9, 0.9, extra=None),
        row("20190101_000003", "ClearAurora", 0.7, 0.9, extra=0.1),
        row("20200101_000000", "ClearNoAurora", None, 0.7, extra=None),
        row("20200101_000001", "CloudyNoAurora", None, None, extra=None),
    ]
    result = metrics.summarize(rows)
    json.dumps(result, allow_nan=False)
    assert result["primary_stratum"] == "NoAurora"
    assert result["secondary_stratum"] == "Aurora"
    assert result["majority_cloud"] == {"threshold": 0.5, "comparison": ">"}

    primary = result["strata"]["NoAurora"]
    coverage = primary["coverage"]
    assert coverage["total"] == 5
    assert coverage["common_finite"] == 2
    assert coverage["all_missing"] == 1
    assert coverage["common_finite_dates"] == 1
    assert coverage["by_method"] == {
        "original": {"finite": 3, "missing": 2},
        "current": {"finite": 4, "missing": 1},
        "extra": {"finite": 2, "missing": 3},
    }
    assert coverage["by_class"]["clear"]["total"] == 3
    assert coverage["by_class"]["cloudy"]["common_finite"] == 1
    assert primary["by_year"]["2019"]["common_finite"] == 2
    assert primary["by_year"]["2020"]["common_finite"] == 0
    assert primary["by_year"]["2020"]["by_class"]["cloudy"]["all_missing"] == 1

    original = primary["methods"]["original"]
    assert original == {
        "auc": 0.5,
        "confusion": {"tn": 1, "tp": 0, "fn": 1, "fp": 0},
        "sensitivity": 0,
        "specificity": 1,
        "balanced_accuracy": 0.5,
        "class_medians": {"clear": 0.5, "cloudy": 0.5},
    }
    assert primary["methods"]["current"]["auc"] == 1
    assert primary["auc_delta_current_minus_original"] == 0.5
    assert primary["auc_delta_bootstrap"]["interval"] is None

    secondary = result["strata"]["Aurora"]
    assert secondary["coverage"]["total"] == 1
    assert secondary["methods"]["original"] == {
        "auc": None,
        "confusion": {"tn": 0, "tp": 0, "fn": 0, "fp": 1},
        "sensitivity": None,
        "specificity": 0,
        "balanced_accuracy": None,
        "class_medians": {"clear": 0.7, "cloudy": None},
    }


def test_bootstrap_resamples_whole_dates_and_matches_pairwise_auc():
    rows = [
        row("20190101_000000", "ClearNoAurora", 0.5, 0.1),
        row("20190101_000001", "ClearNoAurora", 0.1, 0.1),
        row("20190102_000001", "CloudyNoAurora", 0.5, 0.6),
        row("20190102_000002", "CloudyNoAurora", 0.9, 0.9),
        row("20190103_000000", "ClearNoAurora", 0.9, 0.1),
        row("20190104_000000", "CloudyNoAurora", 0.1, 0.8),
    ]

    def brute_auc(method, clear, cloudy):
        comparisons = []
        for a, b in product(clear, cloudy):
            clear_score = a["scores"][method]
            cloudy_score = b["scores"][method]
            comparisons.append((cloudy_score > clear_score) + 0.5 * (cloudy_score == clear_score))
        return sum(comparisons) / len(comparisons)

    dates = [[r for r in rows if r["id"][9:17] == f"2019010{day}"] for day in range(1, 5)]
    rng = np.random.default_rng(metrics.BOOTSTRAP_SEED)
    expected = []
    for indices in rng.integers(len(dates), size=(metrics.BOOTSTRAP_DRAWS, len(dates))):
        draw = [r for index in indices for r in dates[index]]
        cloudy = [r for r in draw if r["label"] == "CloudyNoAurora"]
        clear = [r for r in draw if r["label"] == "ClearNoAurora"]
        if clear and cloudy:
            expected.append(brute_auc("current", clear, cloudy) - brute_auc("original", clear, cloudy))

    result = metrics.summarize(rows)
    assert result == metrics.summarize(list(reversed(rows)))
    primary = result["strata"]["NoAurora"]
    assert primary["methods"]["original"]["auc"] == 0.5
    assert primary["auc_delta_current_minus_original"] == 0.5
    assert primary["methods"]["original"]["balanced_accuracy"] == 0.5
    interval = primary["auc_delta_bootstrap"]
    assert interval["dates"] == 4
    assert interval["dates_by_class"] == {"clear": 2, "cloudy": 2}
    assert 0 < interval["valid_draws"] == len(expected) < interval["attempted_draws"]
    assert interval["interval"] == pytest.approx(np.percentile(expected, [2.5, 97.5]))


def test_empty_or_all_missing_have_no_auc_or_interval():
    result = metrics.summarize([])
    for stratum in result["strata"].values():
        assert stratum["coverage"]["total"] == 0
        assert stratum["by_year"] == {}
        assert stratum["methods"]["original"]["auc"] is None
        assert stratum["auc_delta_bootstrap"]["interval"] is None
    rows = [
        row("20190101_000000", "ClearAurora", None, None),
        row("20190102_000000", "CloudyAurora", None, None),
    ]
    secondary = metrics.summarize(rows)["strata"]["Aurora"]
    assert secondary["coverage"]["all_missing"] == 2
    assert secondary["coverage"]["common_finite"] == 0
    assert secondary["methods"]["current"]["class_medians"] == {"clear": None, "cloudy": None}
    assert secondary["auc_delta_current_minus_original"] is None
    assert secondary["auc_delta_bootstrap"]["attempted_draws"] == 0


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -0.01, 1.01, True, "0.4"])
def test_invalid_scores_raise(score):
    with pytest.raises(ValueError, match="Invalid cloud fraction"):
        metrics.summarize([row("20190101_000000", "ClearAurora", score, 0.1)])


def test_invalid_filename_label_duplicate_and_method_schema_raise():
    valid = row("20190101_000000", "ClearAurora", 0, 1)
    with pytest.raises(ValueError, match="Duplicate KHOnet filename"):
        metrics.summarize([valid, valid])
    with pytest.raises(ValueError, match="Invalid KHOnet filename"):
        metrics.summarize([dict(valid, id="path/LYR-Sony-20190101_000000.jpg")])
    with pytest.raises(ValueError, match="Invalid timestamp"):
        metrics.summarize([row("20190229_000000", "ClearAurora", 0, 1)])
    with pytest.raises(ValueError, match="Invalid KHOnet label"):
        metrics.summarize([dict(valid, label="Cloudy")])
    with pytest.raises(ValueError, match="Missing original or current"):
        metrics.summarize([dict(valid, scores={"current": 0.1})])
    with pytest.raises(ValueError, match="Inconsistent score methods"):
        metrics.summarize([valid, row("20190101_000001", "CloudyAurora", 0, 1, extra=None)])
