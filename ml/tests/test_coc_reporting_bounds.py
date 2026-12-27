"""Check shared-truth bounds against exhaustive integer completions."""

from itertools import product

import pytest

from ml.eval.coc_reporting_bounds import outcomes, score


def brute(counts, support, predictions):
    s, c, b = counts
    missing = support - sum(counts)
    results = set()
    for blocked in range(b, b + missing + 1):
        d = support - blocked
        for cloudy in range(c, d - s + 1):
            results.add(
                tuple(
                    int(10 * blocked > 3 * support or 4 * abs(cloudy * q - p * d) > d * q)
                    for p, q in predictions
                )
            )
    return results


def test_all_small_images_including_equality_at_both_thresholds():
    for n in range(1, 11):
        for v in product(range(n + 1), repeat=3):
            if sum(v) > n:
                continue
            for pred in [[(0, 1)], [(1, 4), (3, 4)], [(3, 8), (4, 5), (2, 3)], [(1, 1), (0, 1), (1, 3)]]:
                assert set(outcomes(v, n, pred)) == brute(v, n, pred)
    assert outcomes([6, 1, 3], 10, [(11, 28)]) == [(0,)]  # error exactly 1/4
    assert outcomes([6, 0, 4], 10, [(0, 1)]) == [(1,)]


def test_opposite_reports_cannot_both_be_right():
    possible = outcomes([0, 0, 0], 100, [(0, 100), (100, 100)])
    assert set(possible) == {(0, 1), (1, 0), (1, 1)}
    r = score([(possible, [["screen", "base"], ["base"]])], ["screen", "base"])
    assert r["base"]["certain_bad"] == 0 and r["base"]["possible_bad"] == [1, 2]
    assert r["base"]["screen_minus_arm"] == [-1, 0]
    assert r["screen"]["possible_bad"] == [0, 1] and r["screen"]["screen_minus_arm"] == [0, 0]


def test_invalid_predictions_or_groups_fail_closed():
    for pred in [[], [(1, 0)], [(2, 1)], [(0.0, 2)], [(1, 1)] * 4]:
        with pytest.raises(ValueError):
            outcomes([1, 0, 0], 2, pred)
    with pytest.raises(ValueError):
        score([([(1, 0)], [["base"]])], ["screen", "base"])
