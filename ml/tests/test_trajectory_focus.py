"""Tests for simulated autofocus acquisition order and physical scoring."""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from ml.eval.bge import trajectory_focus as focus


def test_backlash_play_depends_on_direction_and_retains_position_before_take_up():
    t = focus.Timeline(10000, focus.Timing(), 20, 1)
    for pos in (9995, 9975, 9985, 10005):
        t.move(pos)
    assert [m["applied"] for m in t.motion] == [10000, 9995, 9995, 10005]
    assert [m["slack"] for m in t.motion] == [5, 20, 10, 0]
    assert t.physical_travel == 15
    assert t.reversals == 2
    assert focus.Timeline(10000, focus.Timing(), 20, -1).initial_applied == 10020


def test_exposure_clock_and_clone_charge_unshared_moves_only():
    t = focus.Timeline(10000, focus.Timing(), 0, 1)
    t.move(10050)
    row = t.exposure("coarse", 0)
    assert row["exposure_start_ms"] == 370
    assert row["exposure_mid_ms"] == 870
    assert row["readout_end_ms"] == 1870
    q = t.fork()
    q.move(10010)
    assert t.ms == 1870 and q.ms == 2220
    assert t.applied == 10050 and q.applied == 10010


def test_factors_are_independent_and_loaded_directions_balanced():
    field = focus.scenes.FAMILIES["moffat_weak"]
    seed = focus.SEEDS[0]
    assert Counter(map(focus.directions, focus.SEEDS)) == {(1, 1): 2, (-1, 1): 2, (1, -1): 2, (-1, -1): 2}

    def E(cfg):
        return focus.Environment(seed, field, focus.CONDITIONS[cfg], 1)

    assert E("drift").at(32125) == (1.0, 0.8)
    assert E("weather").at(32125) == E("all").at(32125) == E("weather_slack").at(32125)
    assert E("weather").drift_at(100_000) == 0
    assert E("all").drift_at(100_000) == E("drift").drift_at(100_000) == 8.0
    assert E("weather").at(32126) != E("weather").at(32125)


class Widths:
    @staticmethod
    def originals(frames):
        return [dict(hfr=2.0, star_count=3) for _ in frames]

    tracked = originals


def acquisition(gap=0):
    t = focus.Timeline(10000, focus.Timing(), gap, 1)

    def render(ident, capture):
        return SimpleNamespace(id=ident, input_hashes=lambda: {"pixel": ident}), {}

    return focus.Acquisition(t, render, Widths(), "test")


def test_recovery_waypoint_never_captures_out_of_station_order():
    a = acquisition()
    a.measure("coarse", list(range(9850, 10151, 50)), staged=True)
    rows = a.measure("recovery", list(range(9600, 9901, 50)), staged=True)
    assert a.history.path[8:10] == [9750, 9600]
    assert a.preflights[-1]["move_waypoints"] == a.history.path[8:]
    assert a.preflights[-1]["restore_waypoints"] == [10000]
    actual = [a.log[x]["commanded"] for x in a.history.frames[-21:]]
    assert actual == [p for p in range(9600, 9901, 50) for _ in range(3)]
    assert [row["position"] for row in rows] == actual


def test_causal_retry_reuses_exact_capture_but_charges_fresh_stage_at_later_time():
    a = acquisition(20)
    coarse = list(range(9850, 10151, 50))
    first = a.measure("coarse", coarse, staged=True)
    restore = fit_target(None, a.history)
    before = a.history.ms
    repeated = a.measure("coarse", coarse, tracked=True, retry=True, staged=True)
    assert repeated == first
    assert a.history.ms == before and len(a.history.frames) == 21
    second = a.measure("fine", [10000], tracked=True, retry=True, staged=True)
    assert a.log[second[0]["frame_id"]]["exposure_start_ms"] == before
    assert len(a.history.frames) == 24
    assert a.log[second[0]["frame_id"]]["applied"] == restore["applied_terminal"]


def fit_target(best, timeline):
    scene = SimpleNamespace(true_at=lambda ms: 9975.0 + 0.08 * ms / 1000)
    return focus.landed(timeline, best, "no_bracket" if best is None else None, scene)


def test_end_epoch_physical_result_and_refusal_remain_distinct():
    t = focus.Timeline(10000, focus.Timing(), 20, 1)
    t.move(10050)
    refused = fit_target(None, t.fork())
    assert refused["commanded_terminal"] == 10000 and refused["applied_terminal"] == 10020
    assert refused["physical_restore_offset"] == 20 and refused["physical_error"] is None
    landed = fit_target(10000, t)
    assert landed["commanded_classification"] == "correct" and landed["classification"] == "wrong"
    assert landed["initial_epoch_error"] == 45 and landed["physical_error"] < 45
    assert landed["n_scan_moves"] == 1 and landed["scan_ms"] == 370
    assert landed["scan_command"] == landed["scan_applied"] == 10050


def test_over_budget_stage_is_denied_before_exposure_or_motor_move():
    a = acquisition()
    for stage in ("coarse", "fine", "recovery"):
        a.measure(stage, list(range(9850, 10151, 50)), staged=True)
    before = a.history.ms, a.history.path.copy(), a.history.frames.copy()
    with pytest.raises(focus.BudgetExceeded):
        a.measure("new", [10000], tracked=True, retry=True)
    assert (a.history.ms, a.history.path, a.history.frames) == before
    assert a.preflights[-1]["allowed"] is False and a.preflights[-1]["new"] == 3


def test_same_scene_time_and_position_produce_identical_pixels():
    field = focus.scenes.FAMILIES["moffat_weak"]
    scene = focus.Scene(field, focus.SEEDS[0], focus.CONDITIONS["all"], 1)
    a, ca = scene.render("alpha", dict(exposure_mid_ms=44000, applied=10018))
    b, cb = scene.render("beta", dict(exposure_mid_ms=44000, applied=10018))
    c, cc = scene.render("gamma", dict(exposure_mid_ms=44500, applied=10018))
    assert ca == cb and a.input_hashes() == b.input_hashes()
    assert a.input_hashes() != c.input_hashes()
    assert not np.array_equal(a.image, c.image) and ca["truth_at_exposure"] != cc["truth_at_exposure"]


def test_summary_separates_starless_and_reports_paired_physical_cost():
    t = focus.Timeline(10000, focus.Timing(), 20, 1)
    t.move(10050)
    true = fit_target(10000, t.fork())
    blank = focus.landed(t.fork(), None, "no_width", SimpleNamespace(true_at=lambda _: None))
    names = ("staged_retry", "wide_retry", "wide_symmetric", "wide_regularized")
    rows = [
        dict(condition="slack", field=field, arms=dict.fromkeys(names, receipt))
        for field, receipt in [("star", true), ("blank", blank)]
    ]
    summary = focus.summarize(rows)["slack"]
    assert summary["arms"]["wide_regularized"]["stellar"] == 1
    assert summary["by_field"]["blank"]["wide_regularized"]["physical"] == {"declined": 1}
    assert summary["regularized_vs"]["staged_retry"]["changes"]["shared_absolute_physical_error"] == dict(
        n=1, median=0.0
    )
