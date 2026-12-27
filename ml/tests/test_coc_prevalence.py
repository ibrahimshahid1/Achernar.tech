"""The class score switch may see only acquisition evidence."""
import pytest
import torch

from ml.eval import coc_prevalence as experiment


def test_camera_tiles_and_past_rgb_only():
    active = torch.zeros((128, 128), dtype=torch.bool)
    active[8, :10] = True
    current = torch.zeros(3, 128, 128)
    current[2, 8, :2] = 1.
    prior = torch.zeros_like(current)
    prior[2, 8, :1] = 1.
    args = (active, [45, 45, 10])
    area = experiment.coverage(current, prior, *args)
    assert area == dict(current=2, prior=1, support=10, fit_blocked=10, fit_total=100)
    decision = experiment.routes(area)
    assert decision["present_area"] == "weighted_temporal"
    assert decision["paired_area"] == "shifted_mask"  # strict >, including the prior
    assert decision["paired_preserve"] == "routed_weighted_temporal"
    prior[2, ~active] = 99.
    assert experiment.coverage(current, prior, *args) == area
    prior[2, 8, 1] = .1
    decisions = experiment.routes(experiment.coverage(current, prior, *args))
    assert decisions["paired_area"] == decisions["paired_preserve"] == "weighted_temporal"


def test_missing_or_impossible_camera_area():
    assert set(experiment.routes(None).values()) == {"original"}
    with pytest.raises(ValueError):
        experiment.routes(dict(current=2, prior=-2, support=4, fit_blocked=1, fit_total=10))
    a = torch.zeros((3, 128, 128))
    with pytest.raises(ValueError):
        experiment.coverage(a, a, torch.zeros_like(a[0], dtype=torch.bool), [45, 45, 10])
    with pytest.raises(ValueError):
        experiment.coverage(a, a, torch.ones_like(a[0], dtype=torch.bool), [45, 45, -1])


def test_shift_changes_only_obstruction():
    temporal = torch.tensor([[1., 1.1, 1.2], [.9, .1, 3.1], [1., .9, 1.4]])
    values = torch.tensor([-1., 0., 1.])
    # The first adjusted argmax would be clear. Retain the original cloud choice.
    assert experiment.shifted_labels(temporal, values).tolist() == [1, 2, 0]
    with pytest.raises(ValueError):
        experiment.shifted_labels(temporal, torch.full((3,), float("nan")))


def test_diagnostics_rejects_change_to_the_selected_arm():
    area = dict(current=2, prior=2, support=10, fit_blocked=10, fit_total=100)
    row = dict(name="a", area=area, counts=dict.fromkeys(experiment.NAMES, [0]))
    assert experiment.diagnostics({}, [[row]], {"a": {}})["by_seed_coverage"][0]["both_above"] == 1
    row["counts"]["paired_area"] = [1]
    with pytest.raises(ValueError, match="recorded rule"):
        experiment.diagnostics({}, [[row]], {"a": {}})
    with pytest.raises(ValueError, match="eligibility"):
        experiment.diagnostics({}, [[row]], {"a": None})
