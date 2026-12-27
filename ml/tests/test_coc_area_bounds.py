"""What can be known about an image with a partially labeled camera aperture?"""

from itertools import product

import numpy as np
import pytest
import torch

from ml.eval.coc_area_bounds import area, bounds, summarize


def test_bounds_are_attained_on_every_small_annotation():
    for support in (1, 2, 3, 4):
        for sample in product(range(4), repeat=support):
            known = [sample.count(k) for k in range(3)]
            proof = bounds(known, support)
            cloud, blocked = [], []
            for rest in product(range(3), repeat=sample.count(3)):
                sky = known[0] + rest.count(0)
                b = known[2] + rest.count(2)
                n = known[1] + rest.count(1)
                blocked.append(b / support)
                if sky + n:
                    cloud.append(n / (sky + n))
            assert proof["blocked_range"] == [min(blocked), max(blocked)]
            assert proof["cloud_range"] == ([min(cloud), max(cloud)] if cloud else None)
            expected = "high" if min(blocked) > 0.30 else "low" if max(blocked) <= 0.30 else "ambiguous"
            assert proof["gate"] == expected
            assert proof["possibly_no_sky"] == (max(blocked) == 1)


def test_gate_is_strict_and_keeps_ambiguous_outcomes():
    assert bounds([7, 0, 3], 10)["gate"] == "low"
    assert bounds([0, 7, 1], 10)["gate"] == "low"
    assert bounds([0, 0, 3], 10)["gate"] == "ambiguous"
    assert bounds([0, 0, 4], 10)["gate"] == "high"
    assert bounds([0, 0, 0], 10)["cloud_range"] == [0.0, 1.0]
    for c, n in (([0, 0, 0], 0), ([1, 0, 0], -1), ([0, 0, 20], 8), ([1], 5), ([-1, 0, 0], 5)):
        with pytest.raises(ValueError):
            bounds(c, n)


def test_predictor_separates_support_changes_from_projection():
    keep = torch.tensor([[True, True, False], [True, False, False]])
    native = torch.tensor([[True, False, False], [True, False, False]])
    active = torch.tensor([[False, True, True], [True, True, True]])
    result = area(keep, np.array([2, 0, 2]), native, active)
    assert result["partial"] == 2 / 3 and result["intersection"] == 0.5 and result["full"] == 0.2
    assert result["counts"] == [1, 0, 1] and result["outside"] == 1 and result["gate"] == "ambiguous"
    r = summarize(
        [dict(area=dict(result, model=0.35), high_on_partial=True), dict(area=None, high_on_partial=True)]
    )
    group = r["high_on_partial"]
    assert group["unknown"] == 1 and group["confirmed_miss"] == 0
    assert group["transitions"]["intersection_to_full"]["opened"] == 1
    assert group["transitions"]["full_to_model"]["closed"] == 1
