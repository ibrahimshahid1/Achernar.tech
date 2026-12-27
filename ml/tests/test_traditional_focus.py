"""Contracts for conventional focus acquisition/fit comparisons."""
import math

import pytest

from ml.eval.bge.traditional_focus import conventional_fit, run_conventional


def captures(center, shape, *, count=None, sequence=3):
    def callback(stage, positions):
        assert stage == "coarse"
        return [dict(position=x, frame_id=f"{x}:{i}", hfr=shape(x-center, i),
                     star_count=3 if shape(x-center, i) is not None else 0)
                for x in positions for i in range(sequence) if count is None or count(x, i)]
    return callback


@pytest.mark.parametrize("mode, shape", [
    ("quadratic", lambda dx, _: 1.5 + .0001 * dx * dx),
    ("v_curve", lambda dx, _: 1.5 + .04 * abs(dx)),
    ("hyperbola", lambda dx, _: 1.5 * math.hypot(1, dx / 60)),
])
def test_curve_modes_find_interior_focus(mode, shape):
    rows = captures(10013, shape)("coarse", list(range(9850, 10151, 50)))
    fit = conventional_fit(rows, mode)
    assert fit["best_position"] == 10013
    assert fit["r_squared"] > .99


def test_loose_minimum_records_misleading_edge_while_models_abstain():
    rows = captures(10000, lambda dx, _: 5. + dx/100)("coarse", list(range(9850, 10151, 50)))
    assert conventional_fit(rows, "observed")["best_position"] == 9850
    assert conventional_fit(rows, "bracketed_observed")["best_position"] is None
    assert conventional_fit(rows, "best_guarded")["best_position"] is None


def test_wide_sweep_reserves_travel_and_counts_missing_exposures():
    measure = captures(10000, lambda *_: None)
    blocked = run_conventional(10000, measure, schedule="21x50", exposure_cap=63, travel_cap=1999)
    assert blocked["reason"] == "budget_preflight" and blocked["frame_count"] == 0
    permitted = run_conventional(10000, measure, schedule="21x50", exposure_cap=63, travel_cap=2000)
    assert permitted["frame_count"] == 63 and permitted["travel"] == 2000
    assert permitted["path"][0] == permitted["path"][-1] == 10000


def test_expansion_reuses_rows_and_follows_evidence_under_caps():
    measure = captures(10300, lambda dx, _: 1.5 + .0001 * dx * dx)
    result = run_conventional(10000, measure, schedule="expanding", mode="quadratic", exposure_cap=42, travel_cap=1200)
    assert result["best_position"] == 10300
    assert result["positions"][-1] >= 10350
    assert 21 < result["frame_count"] <= 42 and result["travel"] <= 1200
    assert len(result["frame_ids"]) == len(set(result["frame_ids"]))


def test_minority_repeats_cannot_choose_an_observed_bracket():
    rows = captures(10000, lambda dx, i: 0.001 if dx==0 and i==0 else None if dx==0 else 3. + abs(dx)/100)(
        "coarse", list(range(9850, 10151, 50)))
    assert conventional_fit(rows, "observed")["best_position"] == 10000
    assert conventional_fit(rows, "bracketed_observed")["best_position"] is None
