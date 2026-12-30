"""Recorded cadence and clock changes do not certify sky state."""
import pytest

pytest.importorskip("torch")

from ml.eval import coc_cadence_source as source


def test_cadence_strata_retain_all_ages():
    assert [source.stratum(n) for n in (0, 6, 97, 301, 353, 1146, 1211)] == [
        "missing", "isolated", "isolated", "short", "short", "long", "long"]


def test_within_episode_compares_pooled_annotated_sky_per_mode_only():
    def row(age, group, clear, cloudy):
        return dict(age=age, group=group, clear=clear, cloudy=cloudy, hour=9, luma=.4, blocked=900)

    value = source.describe([row(336, "one", 3, 1), row(1201, "one", 1, 0), row(1205, "one", 0, 3),
                             row(1205, "two", 2, 0), row(336, "two", 0, 0), row(6, "two", 1, 1)])
    assert value["long"]["cloud_share_of_sampled_sky"] == .5
    assert value["short"]["cloud_share_of_sampled_sky"] == .25
    assert value["isolated"]["images"] == 1
    assert value["missing"]["cloud_share_of_sampled_sky"] is None
    changes = value["within_episode_long_minus_short_pp"]
    assert changes["stats"]["n"] == 1 and changes["stats"]["median"] == 50


def test_clock_shift_uses_separate_medians_and_preserves_coverage():
    def pair(a, b):
        return {"actual": a, "336": a, "1200": b}

    complete = dict(counterfactual=[pair(.3, .2), pair(.1, .8), pair(.2, .4)])
    missing = dict(counterfactual=[pair(.3, .6), pair(.4, .8), pair(.3, None)])
    result = source.sensitivity([complete, missing])
    assert result["images"] == 2
    assert result["signed_cloud_shift_pp"]["n"] == 1
    assert result["signed_cloud_shift_pp"]["median"] == pytest.approx(20)
    with pytest.raises(ValueError):
        source.sensitivity([dict(counterfactual=[])])
