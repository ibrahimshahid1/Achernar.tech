"""Frozen TREx date selection and retrospective motion-control checks."""
from datetime import date
import json

import numpy as np
import pytest

from ml.eval import coc_trex_direct_motion as motion, coc_trex_offset_nights as offsets


def test_station_roster_and_target_lags(tmp_path):
    schedule = offsets.schedule()
    assert len(schedule) == len(set(schedule)) == 8
    assert schedule[0] == ("atha_rgb-07", date(2024, 1, 11))
    assert schedule[-1] == ("rabb_rgb-06", date(2025, 1, 6))
    assert offsets.anchors(0) == [(20, 0), (14, 8), (0, 0), (3, 0)]
    assert offsets.anchors(12)[1] == (15, 0)
    for slot in range(20):
        stamps = [20*m+s for m, s in offsets.anchors(slot)]
        assert [stamps[0]-v for v in stamps] == [0, 112, 400, 340]
    for invalid in (-1, 20, True, 3.5):
        with pytest.raises(ValueError, match="slot"):
            offsets.anchors(invalid)
    paths = [f"{d:%Y/%m/%d}/{cam}/ut06/{d:%Y%m%d}_06{minute:02d}_{cam}_full.h5"
             for cam, d in schedule for minute in offsets.maps.MINUTES]
    (tmp_path / "sources.txt").write_text("\n".join(paths)+"\n")
    records = [dict(path=path) for path in paths]
    downloads = tmp_path / "downloads.json"
    downloads.write_text(json.dumps(records))
    assert list(offsets.index(tmp_path)) == schedule
    downloads.write_text(json.dumps(records[::-1]))
    with pytest.raises(ValueError, match="Schedule"):
        offsets.index(tmp_path)


def test_missing_night_is_retained_outside_evaluated_denominator(tmp_path):
    camera, day = offsets.schedule()[4]
    entries = {m: dict(unavailable="missing") for m in offsets.maps.MINUTES}
    result = offsets.one_night(camera, day, entries, None, tmp_path, tmp_path)
    assert result["attempted"] == 20 and result["unavailable"] == 6
    assert result["evaluated"] == result["supported"] == 0


def test_no_combining_independent_requirements_across_slots():
    def row(tracks, rim, other, fault=None):
        checks = {name: dict(supported=name == fault) for name in offsets.maps.CONTROL_NAMES}
        checks["sidereal"] = dict(supported=tracks)
        pairs = [dict(fixed_rim=True, other=True, pairwise="aligned", vetoes=[]),
                 dict(fixed_rim=rim, other=other, pairwise="unknown", vetoes=["core_alignment"])]
        return dict(checks=checks, pairs=pairs)

    partial = [row(False, True, True), row(True, False, True), row(True, True, False)]
    assert offsets.summarize(partial)["supported"] == 0
    complete = partial + [row(True, True, True)]
    summary = offsets.summarize(complete)
    assert summary["supported"] == 1 and summary["original_clear_both"] == 0
    assert summary["vetoes"] == {"core_alignment": 4}
    for control in ("reversed", "shifted_full", "shifted_interior", "swapped_times"):
        breached = offsets.summarize(complete + [row(False, True, True, control)])
        assert breached["failed_controls"] and breached["supported"] == 0


def test_exact_differencing_removes_sensor_texture_and_refuses_static_pixels():
    rng = np.random.default_rng(127)
    shape = (480, 480)
    points = np.column_stack(np.where(np.ones(shape, dtype=bool)))[::257]
    points = points[((points > 10) & (points < 470)).all(axis=1)]
    projected = points + (4, 3)
    poses = dict(sidereal=projected, neighbor=projected+(1, 0), stationary=points)
    fixed = rng.normal(0, 40, shape)
    refs = [fixed + rng.normal(0, .05, shape) for _ in range(2)]
    sky = rng.normal(size=shape)
    source, target = sky+fixed, np.roll(sky, (4, 3), axis=(0, 1))+fixed
    result = motion.measure(source, target, refs, (points, poses))
    assert result["both"] and len(result["tests"]) == 2
    assert not motion.measure(source, source, refs, (points, poses))["both"]
    assert not motion.measure(source, np.roll(target, motion.SHIFT, axis=(0, 1)),
                              refs, (points, poses))["both"]


def test_lag_coincidence_and_negative_controls_are_mandatory():
    def trial(lag, vote, shift=False):
        return dict(age_s=lag, observed=dict(both=vote, tests=[dict(gap=.01)]*2),
                    controls={key: dict(both=key == "shift" and shift)
                              for key in ("duplicate", "wrong_epoch", "shift")})

    rows = [{336: trial(336, True), 1200: trial(1200, False)},
            {336: trial(336, False), 1200: trial(1200, True)}]
    assert motion.summarize(rows)["both_lags"] == 0
    rows.append({lag: trial(lag, True) for lag in motion.LAGS})
    assert motion.summarize(rows)["both_after_controls"] == 1
    rows[0][336] = trial(336, True, shift=True)
    result = motion.summarize(rows)
    assert result["both_lags"] == result["control_votes"] == 1
    assert result["both_after_controls"] == 0
