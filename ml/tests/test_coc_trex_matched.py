"""Matched TREx probes require exact nominal camera slots and preserve gaps."""
from datetime import timedelta

import pytest

from ml.eval import coc_trex as trex, coc_trex_matched as matched


def test_fixed_slots_cross_a_minute_without_using_nearby_or_cross_camera_frames():
    minute = trex.utc("2024-01-01T06:20:00Z")

    def row(name, seconds, camera="gill_rgb-04", jitter=.2):
        return dict(id=name, camera=camera, utc=trex.iso(minute + timedelta(seconds=seconds+jitter)))

    records = [
        row("start", 0), row("before_boundary", 33), row("at_boundary", 36),
        row("336_start", -336), row("336_before", -303), row("336_at", -300),
        row("1200_start", -1200), row("1200_at", -1164),
        row("wrong_camera", -1167, "other"), row("wrong_slot", -1170),
    ]
    index = matched.slot_index(records)
    planned = list(matched.opportunities(index, {"gill_rgb-04": minute}))
    assert len(planned) == 20
    assert planned[0]["previous"] == {336: "336_start", 1200: "1200_start"}
    assert planned[11]["previous"] == {336: "336_before", 1200: None}
    assert planned[12]["previous"] == {336: "336_at", 1200: "1200_at"}
    assert planned[13]["id"] is None
    assert planned[13]["previous"] == {336: None, 1200: None}


def test_slot_jitter_is_checked_and_does_not_change_nominal_pair():
    records = [
        dict(id="before", camera="gill_rgb-04", utc="2024-01-01T06:14:24.200000Z"),
        dict(id="after", camera="gill_rgb-04", utc="2024-01-01T06:20:00.400000Z"),
    ]
    index = matched.slot_index(records)
    slots = matched.opportunities(index, {"gill_rgb-04": trex.utc("2024-01-01T06:20:00Z")})
    assert next(slots)["previous"][336] == "before"
    assert matched.known_age({"age": 336.2}, 336) == 336.2
    assert matched.known_age({"age": None}, 336) is None
    with pytest.raises(ValueError, match="contradicts"):
        matched.known_age({"age": 339}, 336)
    with pytest.raises(ValueError, match="Duplicate"):
        matched.slot_index(records + [dict(records[0], id="same_slot")])
    with pytest.raises(ValueError, match="cadence"):
        matched.slot_index([dict(records[0], utc="2024-01-01T06:14:25.300000Z")])


def test_summary_compares_only_complete_same_target_histories():
    accepted = dict(age=336, content="paired", model_luma_residual_8bit=3,
                    support_episodes={3: 2, 15: 3})
    denied = dict(age=1200, content="near_duplicate", model_luma_residual_8bit=.5,
                  support_episodes={3: 2, 15: 3})
    absent = dict(age=None, content="missing", model_luma_residual_8bit=None,
                  support_episodes={3: 0, 15: 0})
    scores = {"real_1200": .4, "real_336": .3, "336_pixels_at_1200_age": .35,
              "1200_pixels_at_336_age": .25, "current": .2}
    result = matched.summarize([
        dict(id="a", pairs={336: accepted, 1200: denied}, scores=scores),
        dict(id="b", pairs={336: accepted, 1200: absent}, scores={"real_336": .9}),
        dict(id=None),
    ])
    assert result["all_targets"][1200]["missing_target_slot"] == 1
    assert result["all_targets"][1200]["missing_history_slot"] == 1
    assert result["all_targets"][336]["content_and_fit_supported"] == {3: 2, 15: 2}
    assert result["common_targets"][1200]["content_and_fit_supported"] == {3: 0, 15: 0}
    assert result["both_histories_present"] == result["both_histories_scored"] == 1
    assert result["common_score_changes"]["real_1200_minus_real_336"]["signed_pp"]["median"] == pytest.approx(10)
