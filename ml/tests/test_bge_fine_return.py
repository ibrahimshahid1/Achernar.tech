"""Small deterministic fixtures for the optional local return study."""

import itertools
import math
from dataclasses import replace

import pytest

from ml.eval.bge import fine_return as fine
from ml.eval.bge import fine_return_study as study


def objects(delta, shift, n=4):
    area = 10 + 0.02 * (delta - shift) ** 2
    return [
        fine.photometry.Star(x=i * 20.0, y=14.0, flux=120.0, area=area, hfr=math.sqrt(area), core=0.4)
        for i in range(n)
    ]


@pytest.mark.parametrize("shift", [-7, 0, 1, 8, 17])
def test_finds_sign_and_vertex_from_measured_tracks_in_both_metrics(shift):
    tracks = fine.matched_tracks(*(objects(i, shift) for i in fine.PROBES))
    for metric in study.METRICS:
        decision = fine.decide(tracks, metric)
        assert decision.steps == (0 if abs(shift) < 2 else min(16, shift))
        assert decision.tracks == 4


def test_missing_tracks_outlier_relative_flux_and_disagreement():
    left, center, right = [objects(i, 5) for i in fine.PROBES]
    left[0] = replace(left[0], flux=50.0)
    tracks = fine.matched_tracks(left, center, right)
    assert len(tracks) == 3 and fine.decide(tracks, "area").steps == 5
    assert fine.decide(fine.matched_tracks(left, center[:2], right), "area").reason == "unsupported"
    tracks = tracks + [tuple(reversed(tracks[0]))] * 2
    assert fine.decide(tracks, "area").reason == "split"
    assert fine.decide(list(zip(center, center, center)), "area").reason == "shallow"


def test_preflight_considers_all_returns_cap_and_limits():
    assert fine.preflight([1000], 1000, 42, 51) == "probe"
    assert fine.preflight([1000], 1000, 43, 51) == "exposure_cap"
    assert fine.preflight([1000], 1000, 51, 60) == "probe"
    assert fine.preflight([1000], None, 42, 51) == "declined"
    for x in (80, 49985):
        assert fine.preflight([x], x, 42, 51) == "limits"
    # A direct visit is possible. The sweep and its longest return are not.
    assert fine.preflight([1000, 1500, 1000, 1500, 1000], 1000, 36, 51) == "travel_cap"
    with pytest.raises(ValueError):
        fine.preflight([1000, 1600], 1400, 42, 51)


def test_positive_preload_clears_gap_even_when_no_correction_made():
    for step in range(-fine.STEP, fine.STEP + 1):
        h = fine.sim.Timeline(1016, fine.sim.Timing(), 60, 1)
        final = study.loaded(h, 1000 + step)
        assert final.direction == 1 and final.command == final.applied == 1000 + step
        assert final.path[-1] - final.path[-2] == fine.MARGIN
        assert h.path == [1016] and h.ms == 0


def test_no_free_probe_for_declines_or_exhausted_budget():
    motion = {"exposures": 51, "elapsed_ms": 2000, "travel": 700, "reversals": 1}
    trials = {i: {"baseline": {"passed": True, "area": 1.0}} for i in study.OFFSETS}
    visit = {
        "blank": False,
        "direct": motion,
        "trials": trials,
        "eligibility": {51: "exposure_cap"},
        "seed": 3,
        "offset": 0,
        "field": "unseen",
    }
    decline = dict(visit, trials={}, eligibility={51: "declined"})
    result = study.compare([visit, decline, dict(visit, blank=True)], 51, "area", "stable")
    assert result["all_sampled"][10]["vs_no_update"] == {
        "n": 2,
        "baseline": 1,
        "passed": 1,
        "gains": 0,
        "losses": 0,
    }
    assert result["signed"][0]["n"] == 2 and result["signed"][0]["deliveries"] == 1
    assert result["signed"][0]["ms_per_probe"] is None


def test_nonzero_bias_limits_are_checked_before_simulating():
    assert fine.preflight([49960], 49974, 33, 51) == "probe"
    assert fine.preflight([49960], 49975, 33, 51) == "limits"
    assert study.effective(49990, 10) == 50000
    for position, bias in [(49991, 10), (9, -10), (10, 11)]:
        with pytest.raises(ValueError, match="Out-of-range"):
            study.effective(position, bias)


def test_probe_clock_and_bias_visible_only_in_sensor(monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    observed = []

    def render(stage, capture):
        observed.append(capture)
        return SimpleNamespace(image=np.zeros((40, 40)), masks={}, metadata={"saturation_adu": 100}), {}

    def measure(frame, mask, *, gain):
        return objects(observed[-1]["commanded"] - 1000, 5)

    monkeypatch.setattr(study.quality, "measure", measure)
    prefix = fine.sim.Timeline(1200, fine.sim.Timing(), 60, 1)
    sweep, decisions, receipt = study.probe(SimpleNamespace(render=render), prefix, 1000, 10)
    assert not prefix.frames and prefix.ms == 0
    assert len(sweep.frames) == len(receipt["hashes"]) == 9
    assert [r["commanded"] for r in observed] == [984] * 3 + [1000] * 3 + [1016] * 3
    assert all(r["applied"] == r["commanded"] + 10 for r in observed)
    assert [r["applied"] for r in sweep.frames] == [r["commanded"] for r in observed]
    assert all(a["readout_end_ms"] <= b["exposure_start_ms"] for a, b in itertools.pairwise(observed))
    assert sweep.ms == observed[-1]["readout_end_ms"]
    assert decisions["area"].steps == decisions["hfr"].steps == 5


def test_isolate_reseating_or_timing_gain_from_corrected_command():
    example = [{"passed": True, "baseline": False, "unadjusted": True, "same_epoch": True}]
    assert study.paired(example)["gains"] == 1
    assert study.paired(example, "unadjusted")["gains"] == study.paired(example, "same_epoch")["gains"] == 0
