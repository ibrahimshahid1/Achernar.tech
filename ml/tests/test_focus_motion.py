"""Synthetic path accounting independent of either focus estimator."""
from copy import deepcopy

import pytest

from ml.eval.bge.focus_motion import Timing, trace, play_offsets


def row(path, *, failed=False, count=3):
    return dict(path=path, frame_ids=list(range(count)), frame_count=count,
                travel=sum(abs(x-y) for x, y in zip(path, path[1:])),
                best_position=None if failed else path[-1])


def test_failed_run_keeps_return_and_pause_per_overshoot():
    r = row([1000, 500, 1000, 1500, 1000], failed=True, count=51)
    original = deepcopy(r)
    assert trace(r)["path"] == r["path"]
    plan = trace(r, take_up_steps=50)
    assert r == original
    assert plan["path"] == [1000, 500, 450, 500, 1000, 1500, 1000, 950, 1000]
    assert plan["settle_indices"] == [2, 3, 4, 5, 7, 8]
    assert plan["travel"] == 2200 and plan["added"] == 200
    assert plan["return_reserve_peak"] == 2200
    assert not plan["travel_ok"] and not plan["return_reserve_ok"]
    assert plan["bounds_ok"] and plan["reversals"] == 3


def test_accepted_path_can_exhaust_return_reserve_before_its_terminal_move():
    plan = trace(row([1000, 600, 1100, 1600, 1650]), take_up_steps=25)
    assert plan["travel"] == 1500 and plan["travel_ok"]
    assert plan["return_reserve_peak"] == 2150 and not plan["return_reserve_ok"]


def test_timing_charges_only_nonzero_commands_with_full_exposures():
    plan = trace(row([1100, 1100, 600]), take_up_steps=20)
    t = Timing(1, .5, 100, .5, .1).estimate(plan, compute_s=2)
    assert t["total"] == pytest.approx(3 + 1.5 + 5.4 + .3 + 1 + 2)


def test_play_holds_on_short_reversals_and_outward_approach_takes_up_slack():
    r = row([1000, 800, 810, 830, 835, 830])
    assert play_offsets(r["path"], 20) == [0, 20, 10, 0, 0, 5]
    raw = trace(r, take_up_steps=20)["path"]
    assert play_offsets(raw, 20)[-1] == 0
    assert play_offsets(raw, 35)[-1] == 5


def test_out_of_range_is_flagged_not_clipped_or_silently_omitted():
    p = trace(row([100, 10]), take_up_steps=20)
    assert not p["bounds_ok"] and p["path"] == [100, -10, 10]


@pytest.mark.parametrize("invalid", [
    dict(travel=123), dict(best_position=None), dict(frame_ids=[0, 0, 2]), dict(frame_count=64),
    dict(path=[1000, 1600], best_position=1600, travel=600),
    dict(path=[-10, 800]), dict(path=[1000, 800.0]),
])
def test_corrupt_receipts_fail(invalid):
    with pytest.raises(ValueError):
        trace(dict(row([1000, 800]), **invalid))


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf")])
def test_invalid_times_and_distances_fail(value):
    with pytest.raises(ValueError):
        Timing(1, 1, value, .5, .1).estimate(trace(row([0, 1])), compute_s=0)
    with pytest.raises(ValueError):
        trace(row([0, 1]), take_up_steps=value)
