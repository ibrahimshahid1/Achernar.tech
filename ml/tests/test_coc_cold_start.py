"""Synthetic regression checks for cold reports and paired camera bounds."""

from __future__ import annotations

from fractions import Fraction
from types import SimpleNamespace

import pytest

from ml.eval import coc_cold_start as cold
from ml.eval import coc_cold_start_bounds as bounds


def brute(counts, support, predictions):
    visible = sum(counts[:2])
    possibilities = set()
    for missing_cloud in range(support - sum(counts) + 1):
        for missing_clear in range(support - sum(counts) - missing_cloud + 1):
            final_visible = visible + missing_cloud + missing_clear
            high = 10 * (support - final_visible) > 3 * support
            if high:
                possibilities.add((1,) * len(predictions))
            else:
                truth = Fraction(counts[1] + missing_cloud, final_visible)
                possibilities.add(tuple(int(abs(truth - Fraction(*p)) > Fraction(1, 4)) for p in predictions))
    return possibilities


@pytest.mark.parametrize("counts", ([0, 0, 0], [4, 3, 2], [7, 7, 1], [5, 5, 8]))
def test_joint_six_prediction_bounds_match_exhaustive_integer_grid(counts):
    estimates = [(0, 1), (1, 8), (2, 7), (1, 2), (3, 4), (1, 1)]
    assert set(bounds.joint_outcomes(counts, 20, estimates)) == brute(counts, 20, estimates)


def test_compare_changed_bad_status_even_when_both_reports_are_released():
    # Fully annotated 50% cloud with no obstruction. The first call
    # changes from 50% to 85%; the second is withdrawn and was already bad.
    group = []
    for seed, registered, current in ((17, [1, 2], [17, 20]), (18, [1, 10], None), (19, None, None)):
        decisions = {
            k: {"estimate_counts": e, "abstain": []}
            for k, e in zip(bounds.POLICIES, (registered, current, current, None), strict=True)
        }
        group.append(
            {
                "name": "one",
                "seed": seed,
                "episode": "one",
                "counts": [10, 10, 0],
                "support": 20,
                "gate": "low",
                "outcomes": decisions,
            }
        )
    result = bounds.describe_policies(group)["policies"]["cold_existing"]
    assert result["calls"] == 1 and result["withdrawn_releases"] == 1 and result["added_releases"] == 0
    change = result["bounds"]
    assert change["wrong_change"] == [0, 0]
    assert change["new_bad_reports"] == change["removed_bad_reports"] == [1, 1]
    assert change["common_release_new_bad"] == change["withdrawn_release_bad"] == [1, 1]
    assert change["common_release_removed_bad"] == change["added_release_bad"] == [0, 0]


def test_cold_uses_current_appearance_at_both_frozen_cutoffs(monkeypatch):
    present = {"appearance": [0.1] * 6, "persistence": None, "status": "missing"}

    def features(now, previous, expected, roi):
        assert previous is expected is None
        return present

    monkeypatch.setattr(cold.texture, "image_features", features)
    view = {
        "support": 100,
        "blocked": 0,
        "visible": 100,
        "cloud": 55,
        "current_cloud": 55,
        "uncertain": 0,
        "different": 0,
        "rgb_features": [0.0, 0.0, 0.0],
    }

    def model(n):
        return {"model": {"center": [0.0] * n, "scale": [1.0] * n, "coef": [0.0] * (n + 1)}}

    spec = {
        "cuts": {"persistence": 0.6, "appearance": 0.4, "rgb": 0.6, "eligible_only": 0.6},
        "fits": {"appearance": model(9), "rgb": model(3), "eligible_only": model(10)},
    }
    result = cold.cold_decisions(SimpleNamespace(identifier="test"), None, view, spec, present)
    assert result["cold_existing"]["estimate_counts"] == [55, 100]
    assert result["cold_appearance_cut"]["estimate_counts"] is None
    assert result["cold_appearance_cut"]["active_warnings"] == ["appearance"]
    assert result["hold_on_missing"]["abstain"] == ["hold_missing_history"]


def test_cold_changes_uncertainty_but_never_current_reference_for_paired():
    view = {
        "support": 100,
        "blocked": 10,
        "visible": 90,
        "cloud": 55,
        "current_cloud": 55,
        "uncertain": 10,
        "different": 0,
        "rgb_features": [0.1, 0.2, 0.1],
    }
    registered = {"history": "paired", "camera": dict(view, cloud=25, uncertain=40, different=30)}
    cold.check_camera(view, registered, "test")
    with pytest.raises(ValueError, match="current estimate changed"):
        cold.check_camera(dict(view, current_cloud=56), registered, "test")
    with pytest.raises(ValueError, match="camera evidence changed"):
        cold.check_camera(view, dict(registered, history="missing"), "test")
