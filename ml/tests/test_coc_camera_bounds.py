"""Tests for camera estimates and shared-truth identification bounds."""

from fractions import Fraction
from itertools import product

import numpy as np
import pytest
import torch

from ml.eval import coc_camera_bounds as study
from ml.eval.coc_camera_fractions import fractions


def test_common_obstruction_with_partial_boundary_cells_and_padding():
    active = torch.tensor([[True, True], [False, True]])
    observation = torch.zeros((8, 8), dtype=torch.bool)
    observation[0, :5] = True
    observation[:, 0] = True
    observation[7, 7] = True
    original = torch.zeros((3, 2, 2))
    original[2, 0, 1] = 1
    first = torch.zeros_like(original)
    first[1, 0, :] = 1
    second = torch.zeros_like(original)
    second[1, 1, :] = 1
    second[2, 1, 1] = 2  # must retain the original obstruction decision
    d = fractions(active, observation, original, first, second)
    assert d["camera"] == dict(support=3, visible=2, current=1, temporal=1)
    assert d["labelled"] == dict(support=9, visible=8, current=7, temporal=1)
    with pytest.raises(ValueError):
        fractions(active, observation[1:], original, first, second)


def test_every_small_completion_and_shared_camera_breakpoint():
    predictions = [(2, 7, 9), (3, 2, 4), (0, 3, 4)]
    weights = [0.1, 0.2, 0.7]
    for n in range(1, 9):
        for x in product(range(n + 1), repeat=3):
            clear, cloud, blocked = x
            if sum(x) > n or not clear + cloud:
                continue
            expected = []
            for total in range(clear + cloud, n - blocked + 1):
                for count in range(cloud, total - clear + 1):
                    q = Fraction(count, total)
                    d = sum(
                        w * 100 * (abs(q - Fraction(b, m)) - abs(q - Fraction(a, m)))
                        for (a, b, m), w in zip(predictions, weights, strict=True)
                    )
                    expected.append((abs(q - Fraction(cloud, clear + cloud)), d))
            r = study.identify(x, n, predictions, weights)
            for k in [0, *study.SENSITIVITY, 100]:
                y = [v for u, v in expected if u <= Fraction(k, 100)]
                value = [r["same"]] * 2 if k == 0 else r["free"] if k == 100 else r["scenarios"][str(k)]
                np.testing.assert_allclose(value, [min(y), max(y)], atol=1.0e-12)


def test_shared_truth_cancels_opposite_errors_and_excludes_empty_sky():
    a = study.identify([1, 0, 0], 15, [(0, 1, 1), (1, 0, 1)], [0.5, 0.5])
    assert a["free"] == [0, 0]
    with pytest.raises(ValueError):
        study.identify([0, 0, 2], 3, [(0, 1, 1)], [1.0])
    with pytest.raises(ValueError):
        study.identify([0, 1, 2], 3, [(0, 1, 0)], [1.0])


def test_episode_balance_with_partial_seeds_and_priority_order():
    def example(g, name, s, c):
        return dict(group=g, name=name, seed=s, counts=[1, 0, 0], support=10, camera=c, labelled=c)

    rows = [
        example("x", "one", 17, (0, 1, 1)),
        example("x", "two", 17, (0, 1, 1)),
        example("x", "two", 18, (0, 1, 1)),
        example("y", "three", 18, (0, 0, 1)),
    ]
    assert study.weights(rows) == {("x", 17): 0.125, ("x", 18): 0.25, ("y", 18): 0.5}
    r = study.interval_summary(rows)
    assert r["same"] == 50 and r["free"] == pytest.approx([-40, 50])
    assert r["robustness"]["leave_one_out_max"] == pytest.approx([0, 100])
    top = study.priorities(r, target=23)
    assert top["images"] == 1 and top["order"][0]["name"] == "two"
    assert top["order"][0]["remaining"] == pytest.approx(22.5)
    assert study.priorities(r, target=22)["images"] == 2
    with pytest.raises(ValueError):
        study.interval_summary(rows + rows[:1])
