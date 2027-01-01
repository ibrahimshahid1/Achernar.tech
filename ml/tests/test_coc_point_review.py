"""Checks for the blinded review including finite-population edge cases."""
from fractions import Fraction
from itertools import product
from math import comb

import numpy as np
import pytest

from ml.eval import coc_point_review as review


def test_blind_draw_keeps_known_and_target_disjoint():
    mask = np.full((32, 32), 255)
    mask[:12] = 2
    active = np.ones_like(mask, dtype=bool)
    active[:, -5:] = False
    points, schedule = review.point_set(mask, active, "test", None)
    assert len(set(points)) == 24 and len(set(schedule)) == 256
    assert points[:16] == schedule[:16]
    assert set(points[16:]).isdisjoint(schedule)
    assert all(active.flat[i] and mask.flat[i] == 255 for i in schedule)
    assert all(active.flat[i] and mask.flat[i] == 2 for i in points[16:])
    sentinel, plan = review.point_set(mask, active, "test", 2)
    assert not plan and all(mask.flat[i] == 2 for i in sentinel)
    assert review.point_set(mask, active, "test", None) == (points, schedule)


def test_visible_certificate_budget_matches_exhaustive_completions():
    for clear, cloud, blocked in product(range(3), repeat=3):
        missing = 8-clear-cloud-blocked
        for p in (Fraction(0), Fraction(2, 7), Fraction(1, 2), Fraction(3, 4), Fraction(1)):
            counts = [clear, cloud, blocked]
            if review.truth_bounds(counts, 8, p) != "unknown":
                continue
            budget = review.required(dict(counts=counts, report=[p.numerator, p.denominator],
                                          episode="day", support=8))
            good = [a+c for a in range(missing+1) for c in range(missing+1-a)
                    if review.truth_bounds([clear+a, cloud+c, blocked], 8, p) == "good"]
            if good:
                assert budget["need"] == min(good)
            else:
                assert budget["need"] > missing


def test_hypergeometric_coverage_all_small_populations():
    for total in range(2, 13):
        for draws in range(1, total+1):
            limits = [review.hypergeom_limits(total, draws, k, .05) for k in range(draws+1)]
            for marked in range(total+1):
                misses = sum(comb(marked, k)*comb(total-marked, draws-k)
                             for k, (lo, hi) in enumerate(limits) if not lo <= marked <= hi)
                assert 10*misses <= comb(total, draws)


def test_design_rejects_partial_or_impossible_looks():
    rec = dict(support=100, counts=[0, 40, 0], report=[1, 1])
    for sample in ([0, 15, 0], [0, 64, 0], [-1, 16, 1], [1.0, 15, 0]):
        with pytest.raises(ValueError):
            review.planning_bounds(rec, sample)
    assert review.planning_bounds(dict(rec, support=56), [0, 16, 0]) == "good"


def test_unshuffle_prevents_relabeling(tmp_path):
    (tmp_path / "01.png").write_bytes(b"v1")
    rec = {"readers": {"a": {"order": list(reversed(range(24))), "code": "01",
                             "sha256": review.sha256(b"v1").hexdigest()}}}
    marks = {"01": "CS?B"*6}
    assert review.unshuffle(rec, "a", tmp_path, marks) == list("B?SC"*6)
    with pytest.raises(ValueError):
        review.unshuffle(rec, "a", tmp_path, {"01": "x"*24})
    (tmp_path / "01.png").write_bytes(b"v2")
    with pytest.raises(ValueError):
        review.unshuffle(rec, "a", tmp_path, marks)
