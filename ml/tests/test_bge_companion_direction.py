"""Tests for the predeclared close-direction decision and accounting."""

import pytest

from ml.eval.bge import companion_direction as method
from ml.eval.bge import companion_direction_study as study


@pytest.mark.parametrize(
    "changes, expected",
    [
        ([0.19, 0.19, 0.21], "hold"),
        ([0.19, 0.20, 0.21], "growth"),
        ([-0.21, -0.20, -0.19], "shrinkage"),
        ([0.21, 0.24], "blocked_insufficient"),
        ([-0.6, -0.5, 0.5, 0.6], "blocked_disagreement"),
    ],
)
def test_operating_deadband_and_consensus(changes, expected):
    assert method.decide(changes, method.PRACTICAL)[0] == expected


def test_legacy_rule_holds_small_consistent_changes():
    assert method.decide([0.22, 0.25, 0.30], method.LEGACY)[0] == "hold"


def test_accounting_distinguishes_blocked_hold_wrong_and_false():
    assert method.score("blocked_insufficient", True, "growth", False) == "blocked"
    assert method.score("hold", True, "growth", False) == "miss_in_deadband"
    assert method.score("growth", True, "hold", True) == "false_move_stationary"
    assert method.score("growth", True, "hold", False) == "false_move_neutral"
    assert method.score("growth", True, "shrinkage", False) == "wrong_direction"
    assert method.score("growth", False, "growth", False) == "unverified_move"
    assert method.score("growth", True, "growth", False) == "correct_move"


def test_paired_radius_step_reuses_first_image_and_isolated_primary_geometry():
    args = dict(seed=1726478201, radius=18, ratio=0.06, kind="blend")
    a, _ = study._observations(**args, index=100, delta=-0.33)
    b, _ = study._observations(**args, index=103, delta=0.25)
    assert a[0].input_hashes() == b[0].input_hashes()
    assert a[1].input_hashes() != b[1].input_hashes()
    isolated = study._isolated(b[1])
    assert [s.hfr_true_px for s in isolated.sources] == [s.hfr_true_px for s in b[1].sources[::2]]
    assert [s.x for s in isolated.sources] == [s.x for s in b[1].sources[::2]]
