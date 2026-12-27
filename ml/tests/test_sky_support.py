"""Paired development regressions for the residual noise veto."""
from dataclasses import replace

import numpy as np
import pytest

from ml.eval.bge import noise_challenge as study, sky_support, smooth_study


def example(profile, sky):
    return next(f for p, c, k, f in study.cases(study.DESIGN[0])
                if p == profile and c == "flat" and k == sky)


@pytest.mark.parametrize("profile, reason", [("blank", "few_anchors"), ("gaussian", "different_concentration"),
                                             ("pupil", "noncentral_reference")])
def test_extra_diffuse_sources_reject_the_entire_extraction(profile, reason):
    pytest.importorskip("sep")
    frame = example(profile, "short")
    result = study.trial(frame)
    assert result["info"]["noise_fit"] == "vetoed"
    assert result["info"]["rms_support"]["reason"] == reason
    arms = result["arms"]
    assert arms["proposed"]["false"] > 0
    assert arms["guard"] == arms["fixed"]
    assert arms["guard"]["false"] == arms["guard"]["focus_unmatched"] == 0


def test_supported_stars_and_the_indistinguishable_control():
    pytest.importorskip("sep")
    plain, knots = (study.trial(example("gaussian", k)) for k in ("clean", "same"))
    assert plain["arms"]["guard"]["matched"] == 40
    assert plain["arms"]["fixed"]["matched"] < plain["arms"]["guard"]["matched"]
    assert plain["arms"]["guard"]["false"] == 0
    # The same-width control is an intentionally adverse example. The sky
    # labels assign these round peaks to background despite their star shape.
    assert knots["arms"]["guard"]["false"] > 0


def test_support_decisions_do_not_read_truth_or_masked_pixels():
    pytest.importorskip("sep")
    f = example("gaussian", "clean")
    fake = replace(f, sources=[], background=None, source_image=None, noise_std_sky=None, id="other")
    original = smooth_study.detection_trial(f, 64, refit_noise=True)
    changed = smooth_study.detection_trial(fake, 64, refit_noise=True)
    assert original[-1] == changed[-1]
    assert original[3]["measurement"]["candidates"] == changed[3]["measurement"]["candidates"]
    est = original[3]["estimate"]
    star = original[3]["measurement"]["accepted"][0]
    invalid = np.zeros_like(f.image, dtype=bool)
    invalid[round(star["y"]), round(star["x"])] = True
    assert sky_support.moments(f.image, invalid, est, star, star["hfr_px"]) is None
    assert sky_support.moments(f.image, invalid, est, {"x": 3., "y": 0.}, 2.) is None


def test_reference_matching_is_one_to_one_and_missing_evidence_is_rejected():
    row = {"x": 22., "y": 23.}
    assert sky_support.matches([row, row], [row]) == {0}
    missing = {"detection": {"status": "unsupported"}}
    assert sky_support.confirm(None, None, missing, missing, None, missing)[0] is False
    assert not set(study.DESIGN) & set(study.REPLICATION)
    bad = replace(example("gaussian", "clean"), metadata={"split": "other"})
    with pytest.raises(ValueError, match="development"):
        study.trial(bad)
