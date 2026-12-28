import pytest

from ml.eval.bge import backlash_study as study
from ml.eval.bge import trajectory_focus as sim


def scan(start=10000):
    history = sim.Timeline(start, sim.Timing(), 20, 1)
    history.move(start + 100)
    history.exposure("coarse", 0)
    history.frames.append("frame")
    return history


def record(history, target):
    return dict(best_position=target, reason=None, frame_ids=history.frames.copy())


def scene(condition="all"):
    return study.world(condition, sim.SEEDS[0], "compact_gaussian")


def test_changing_terminal_play_leaves_scan_and_its_loaded_endpoint_intact():
    history = scan()
    history.move(9950)
    command_and_actual = history.command, history.applied
    original_motion, original_clock = history.motion.copy(), history.clock.copy()
    shot, delivered, _ = study.terminal(history, record(history, 9925), scene(), study.Treatment(60, 0))
    assert delivered == 9970
    assert shot["motion"][:len(original_motion)] == original_motion
    assert history.clock == original_clock
    assert history.gap == 20
    assert (history.command, history.applied) == command_and_actual == (9950, 9970)
    assert shot["frame_ids"] == history.frames == ["frame"]
    with pytest.raises(ValueError, match="incompatible"):
        study.terminal(history, record(history, 9925), scene(), study.Treatment(10, 0))


def test_preload_recovers_positive_flank_only_when_the_stroke_clears_the_gap():
    history = scan()
    request = record(history, 10000)
    short, applied_short, _ = study.terminal(history, request, scene(), study.Treatment(60, 25))
    enough, applied_enough, _ = study.terminal(history, request, scene(), study.Treatment(60, 65))
    perturbed, applied_perturbed, residual = study.terminal(history, request, scene(), study.Treatment(60, 65, -5))
    assert short["terminal_slack"] == 35
    assert applied_short == 10035
    assert enough["terminal_direction"] == 1
    assert enough["terminal_slack"] == 0
    assert applied_enough == 10000
    assert perturbed == enough
    assert applied_perturbed == 9995
    assert residual == -5
    assert enough["elapsed_ms"] - short["elapsed_ms"] == 160


def test_preload_outside_bounds_or_travel_reserve_refuses_and_returns():
    history = scan(20)
    shot, _, _ = study.terminal(history, record(history, 10), scene(), study.Treatment(20, 25))
    assert shot["best_position"] is None
    assert shot["action"] == "direct_return"
    assert shot["path"] == [20, 120, 20]

    history = sim.Timeline(10000, sim.Timing(), 20, 1)
    for x in (10500, 10000, 10500, 10000):
        history.move(x)
    shot, _, _ = study.terminal(history, record(history, 9950), scene(), study.Treatment(60, 65))
    assert shot["best_position"] is None
    assert shot["path"] == history.path
    assert shot["travel"] == 2000


def test_refused_return_uses_original_initial_applied_reference():
    history = sim.Timeline(10000, sim.Timing(), 20, -1)
    history.move(10100)
    shot, delivered, _ = study.terminal(history, record(history, None), scene(), study.Treatment(60, 65))
    assert shot["action"] == "loaded_return"
    assert shot["initial_applied"] == 10020
    assert delivered == 10060
    assert shot["physical_restore_offset"] == 40


def test_paired_exposure_has_zero_area_delta_at_best_focus():
    ideal = scene("ideal")
    key = "ideal", sim.SEEDS[0], ideal.field.name, 0
    actual = study.optical_pair(key, 1234, ideal.true_at(1234))
    assert actual["midpoint_ms"] == 1734
    assert actual["actual"] == actual["ideal"]
    assert actual["area_percent"] == 0.0
    degraded = study.optical_pair(key, 1234, ideal.true_at(1234) + 60)
    assert degraded["ideal"] == actual["ideal"]
    assert degraded["area_percent"] > 5.0
