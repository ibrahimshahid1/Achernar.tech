"""Checks for the frozen KHOnet confidence transfer rules."""
import numpy as np
import pytest

from ml.eval import coc_calibrated_kho as transfer
from ml.eval import coc_calibrated_kho_summary as summary
from ml.train.coc_transfer_correction import Correction


def test_temperature_preserves_strict_bounded_sign_and_keep_mask():
    head = Correction(((-2., -1.), (0., 0.), (2., 1.)), (0., 0., 0.))
    logits = np.array([[0., 0., 0.], [0., 1., 0.], [1., 0., 0.], [0., 2., 3.]], dtype=np.float32)
    prior = np.array([[0., 1., 2.], [0., 0., 1.], [1., 0., 0.], [0., 999., 0.]], dtype=np.float32)
    view = transfer.cloud_margins(
        logits, prior, head, {"temperature": (.5, 0.), "affine": (1., -.5)})
    assert view["visible"] == 3
    assert view["cloud"] == dict.fromkeys(transfer.ARMS, 1)
    assert view["zero"]["bounded"] == view["zero"]["temperature"] == 1
    assert view["probability"]["bounded"] == pytest.approx(.5)
    assert view["probability"]["affine"] < .5
    assert sum(view["affine_pixel_transitions"].values()) == 0


def test_affine_flips_only_on_original_visible_support():
    head = Correction(((-4., -1.), (0., 0.), (4., 1.)), (0., 0., 0.))
    logits = np.array([[0., .25, 0.], [0., 2., 0.], [0., .25, 1.]], dtype=np.float32)
    view = transfer.cloud_margins(
        logits, logits, head, {"temperature": (1., 0.), "affine": (1., -2.)})
    assert view["cloud"]["bounded"] == 2
    assert view["cloud"]["affine"] == 0
    assert view["zero"]["affine"] == 1
    assert view["low"]["bounded"] == 1
    assert view["affine_pixel_transitions"] == dict(
        cloud_to_clear_low=1, cloud_to_clear_high=1, clear_to_cloud_low=0, clear_to_cloud_high=0)


@pytest.mark.parametrize("slope, intercept", [(0., 0.), (-1., 0.), (1., .1), (float("nan"), 0.), (True, 0.)])
def test_invalid_temperature_is_rejected(slope, intercept):
    with pytest.raises(ValueError, match="confidence map"):
        transfer.parameters({"external": {"temperature": {"slope": slope, "intercept": intercept}}})


def test_exact_image_majority_ties_are_clear_and_rank_ties_are_half_wins():
    scores, labels = np.array([.5, .6, .5, .7]), np.array([False, False, True, True])
    result = summary.hard_metrics(scores, labels)
    assert result["confusion"] == {"tp": 1, "fp": 1, "tn": 1, "fn": 1}
    assert result["exact_half_images"] == {"clear": 1, "cloudy": 1}
    assert result["cross_class_score_ties"] == 1
    assert result["auc"] == .625


def test_paired_bootstrap_preserves_equal_arms_and_fixed_error_direction():
    labels = np.array([False, True] * 3)
    dates = np.repeat(["20260101", "20260102", "20260103"], 2)
    base = np.array([.6, .8, .7, .9, .1, .8])
    scores = dict.fromkeys(transfer.ARMS, base)
    scores["affine"] = np.array([.2, .8, .3, .9, .1, .8])
    result = summary.paired_bootstrap(scores, labels, dates, draws=40)
    assert result["valid_draws"] == 40
    temp = result["contrasts"]["temperature_minus_bounded"]
    assert temp["auc"] == {"delta": 0., "paired_95": [0., 0.]}
    assert temp["dates_tied"] == 3
    affine = result["contrasts"]["affine_minus_bounded"]
    assert affine["flips"]["clear_recovered"] == 2
    assert affine["dates_improved"] == 2
    assert affine["error_rate_delta_pp"]["cloud_miss_rate"]["delta"] == 0
    assert affine["error_rate_delta_pp"]["false_cloud_rate"]["delta"] < 0
