"""Single-direction terminal motion controls under a fixed exposure history."""

from dataclasses import replace

import pytest

from ml.eval.bge import trajectory_approach as arm
from ml.eval.bge import trajectory_focus as sim


def sample(gap=20, load=1, blank=False):
    field = sim.scenes.FAMILIES["starless_masked_crossing" if blank else "compact_gaussian"]
    scene = sim.Scene(field, sim.SEEDS[0], sim.Condition(gap, drift=True), 1)
    timeline = sim.Timeline(10000, sim.Timing(), gap, load)
    timeline.move(10400)
    detail = timeline.exposure("coarse", 0)
    timeline.frames.append("frame")
    best = None if blank else 10000
    rec = sim.landed(timeline.fork(), best, "no_support" if blank else None, scene)
    return timeline, rec, scene, detail


def test_route_uses_commanded_positions_without_truth_and_respects_transfer_limits():
    path = [10000, 9600, 10000, 10400]
    route, best, action = arm.plan(path, 9630, 1)
    assert best == 9630 and action == "approach"
    assert route[-2:] == [9605, 9630] and max(abs(a - b) for a, b in zip(route, route[1:])) <= 500
    assert path == [10000, 9600, 10000, 10400]
    assert arm.plan([10000, 9970], 10000, -1)[0] == [10000, 9970, 10000]
    for args in (([], 10000, 1), ([10000], 10000, 0), ([10000, 10501], 10000, 1), ([10000], True, 1)):
        with pytest.raises(ValueError):
            arm.plan(*args)


def test_gap_smaller_than_final_approach_cancels_shift_and_debits_drift():
    h, rec, scene, _ = sample()
    assert rec["terminal_slack"] == 20
    result = arm.replay(h, rec, scene, 25)
    assert result["terminal_slack"] == 0
    assert result["travel"] == rec["travel"] + 50
    assert result["p0_at_terminal"] > rec["p0_at_terminal"]
    assert result["frame_ids"] == h.frames == ["frame"]
    assert result["elapsed_ms"] > rec["elapsed_ms"]
    assert arm.replay(h, rec, scene, 10)["terminal_slack"] == 10
    assert h.command == 10400


@pytest.mark.parametrize("load", (-1, 1))
def test_decline_restores_the_original_applied_position(load):
    h, rec, scene, _ = sample(load=load, blank=True)
    result = arm.replay(h, rec, scene, 25)
    assert result["best_position"] is None and result["classification"] == "declined"
    assert result["physical_restore_offset"] == 0
    assert result["terminal_direction"] == load
    assert result["reason"] == "no_support"


def test_out_of_budget_uses_safe_return_or_rejects_corrupt_prefix():
    path = [10000, 10500, 10000, 10500, 10000, 10045]
    route, best, action = arm.plan(path, 10000, 1)
    assert route == path + [10000] and best is None and action == "direct_return"
    assert arm.classic.travel(route) == 2090
    assert arm.plan([0, 20], 10, -1)[1:] == (None, "loaded_return")
    with pytest.raises(ValueError, match="No return"):
        arm.plan(path + [10400], 10000, 1)


def test_restored_timeline_validates_time_path_and_position():
    h, rec, scene, frame = sample()
    captures = {"frame": frame}
    prefix = arm.restore(rec, captures, h.gap, h.timing)
    assert sim.landed(prefix, rec["best_position"], None, scene) == rec
    with pytest.raises(ValueError, match="exposure"):
        arm.restore(rec, {"frame": dict(frame, applied=10401)}, 20, h.timing)
    with pytest.raises(ValueError, match="move"):
        arm.restore(rec, captures, 20, replace(h.timing, command_ms=11))
    with pytest.raises(ValueError, match="Chronology"):
        arm.restore(dict(rec, scan_ms=1), captures, 20, h.timing)
