"""Independent tiny-camera checks for the draft sensitivity envelope."""
from collections import Counter
from itertools import combinations, product
import math

import pytest

from ml.eval.coc_review_robustness import drop_groups, feasible, planning, summarize, uncertain


def completions(known, proposed, open_pixels, budget):
    """Enumerate assignments, without using the histogram shortfall formula."""
    attainable = set()
    for assignment in product(range(3), repeat=len(proposed)+open_pixels):
        cost = sum(x != y for x, y in zip(assignment, proposed))
        if cost > budget:
            continue
        truth = Counter(known + assignment)
        attainable.add((truth[0] + truth[1], truth[1]))
    return attainable


@pytest.mark.parametrize("known", [(0,), (1, 2), (0, 1, 1)])
def test_every_visible_denominator_and_loss_matches_brute_force(known):
    models = [[1, 4, 5, .11], [6, 1, 9, .23], [3, 8, 10, .1]]
    for proposed in product(range(3), repeat=3):
        additions = [proposed.count(c) for c in range(3)]
        counts = [known.count(c) for c in range(3)]
        for extra in (0, 2):
            support = len(known) + len(proposed) + extra
            for budget in range(4):
                points = completions(known, proposed, extra, budget)
                n, low, high = feasible(counts, support, additions, budget)
                assert {(d, y) for d, a, b in zip(n, low, high) for y in range(a, b + 1)} == points
                values = [math.fsum(100*w*(abs(y/d-b/s)-abs(y/d-a/s))
                                    for a, b, s, w in models) for d, y in points]
                actual = uncertain(dict(counts=counts, support=support, predictions=models), additions, budget)
                assert actual == pytest.approx((min(values), max(values)), abs=1.e-10)


def test_failed_dates_do_not_split_the_votes_or_drop_their_weight():
    terms = {"a": [1.5, .2], "b": [.2, 1.6], "c": [.7, .7], "d": [0., 3.]}
    for count in range(5):
        intervals = [(-1-sum(t[0] for t in subset), 2+sum(t[1] for t in subset))
                     for subset in combinations(terms.values(), count)]
        lo = min(x for x, _ in intervals)
        hi = max(y for _, y in intervals)
        assert drop_groups([-1, 2], terms, count) == pytest.approx([lo, hi])


def test_exact_recovery_when_a_whole_episode_can_be_wrong():
    part = dict(counts=[1, 0, 0], support=10, predictions=[[5, 1, 10, .5]])
    pair = list(uncertain(part, [0, 0, 0], 0))
    before = [2*x for x in pair]
    study = dict(parts={name: dict(part, before=pair) for name in "ab"}, free=before)
    reported = {"a": [8, 0, 1], "b": [2, 6, 1]}
    groups = dict.fromkeys("ab", "same")
    after, effects = summarize(study, reported, groups, 0)
    assert after[0] == pytest.approx(after[1])
    assert drop_groups(after, effects, 1) == pytest.approx(before)
    assert summarize(study, reported, groups, 100)[0] == pytest.approx(before)


def test_optimistic_counts_require_excluding_zero_not_reaching_it():
    result = planning([-2, .5], [0.1, .5, .4])
    assert result["min_images_for_temporal_advantage"] == 2
    assert result["min_images_for_current_advantage"] is None
    assert result["optimistic_width_pp"]["3"] == pytest.approx(1.5)


@pytest.mark.parametrize("args", [
    ([0, 0, 2], 3, [0, 1, 0], 1), ([0, 1, 1], 2, [0, 1, 0], 1),
    ([1, 0, 0], 10, [0, 0, 1], 2), ([1, 0, 0], 10, [0, 0, 1], -1),
    ([1, 0, 0], 10, [0, 0, True], 1),
])
def test_invalid_histograms_are_rejected(args):
    with pytest.raises(ValueError):
        feasible(*args)
