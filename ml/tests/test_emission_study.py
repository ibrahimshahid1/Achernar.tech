"""Reproduce a diffuse pedestal failure and verify that support stays fixed."""
from types import SimpleNamespace

import numpy as np
import pytest

from ml.eval.bge import emission_study as study, scenarios


def test_plane_on_diffuse_emission_preserves_accepted_stars():
    result = study.evaluate(scenarios.extended_emission(1726434110))
    old, new = (result["arms"][k] for k in ("before", "after"))
    assert old["accepted"] == new["accepted"] == 16
    assert old["under"] == new["under"]
    for metric in ("false_detections_per_frame", "completeness"):
        assert old["a8"][metric] == new["a8"][metric]
    assert abs(old["a8"]["abs_median_hfr_bias"]) > .007
    assert abs(new["a8"]["abs_median_hfr_bias"]) < .001
    metrics = study.summary([result])
    assert metrics["before"]["over_half"] == 3
    assert metrics["after"]["over_half"] == metrics["worse"] == 0


def test_no_reference_from_self_or_changed_widths():
    # Deliberately supply no crop metadata. An attempt to reuse the target
    # as a third reference would proceed to the missing focus candidates.
    accepted = [dict(family_size=1, hfr_px=2.4) for _ in range(3)]
    sky = SimpleNamespace(spatial_background=SimpleNamespace(invalid_mask=None))
    result = dict(estimate=sky, measurement=dict(accepted=accepted), compact_fits=[0, 1, 2], annular_fits=[])
    img = np.ones((40, 40))
    assert study.refine(img, img == 0, result) == (result, [])
    result["compact_fits"] = [0, 1]
    assert study.refine(img, img == 0, result) == (result, [])


@pytest.mark.parametrize("reason", ["annulus", "family", "mask", "invalid", "nonuniform"])
def test_excluded_sources_keep_their_width(reason, monkeypatch):
    stars = [dict(family_size=1, x=30., y=30., hfr_px=2.4) for _ in range(4)]
    stars[3]["hfr_px"] = 6.
    valid = np.zeros((64, 64), bool)
    bad, invalid = valid.copy(), valid.copy()
    if reason == "mask":
        bad[30, 30] = True
    if reason == "invalid":
        invalid[30, 30] = True
    if reason == "family":
        stars[3]["family_size"] = 2
    if reason == "nonuniform":
        stars[0]["hfr_px"] = 1.
    sky = SimpleNamespace(spatial_background=SimpleNamespace(invalid_mask=invalid))
    parent = dict(stars[3], xmin=22, xmax=37, ymin=22, ymax=37)
    result = dict(estimate=sky, measurement=dict(accepted=stars, focus_candidates=[parent]),
                  compact_fits=[0, 1, 2], annular_fits=[3] if reason == "annulus" else [])
    monkeypatch.setattr(study, "refit", lambda *args: pytest.fail("Unsupported crop"))
    assert study.refine(np.ones(valid.shape), bad, result) == (result, [])


def test_plane_initialization_requires_broad_support():
    y, x = np.mgrid[-16:16, -16:16]
    noise = np.full(x.shape, 10.)
    delta = 60. + .7*x - .2*y
    assert study.initial_plane(delta, noise, x, y) == pytest.approx([60., .7, -.2])
    assert study.initial_plane(delta-60., noise, x, y) is None
    assert study.initial_plane(delta[:8], noise[:8], x[:8], y[:8]) is None
    assert study.initial_plane(np.where(x > 0, delta+200, delta), noise, x, y) is None


def test_no_holdout_evaluation_and_no_measurement_claim_for_empty_support():
    frame = scenarios.extended_emission(113)
    frame.metadata["split"] = "reserved"
    with pytest.raises(ValueError, match="development"):
        study.evaluate(frame)
    empty = study.summary([])
    assert empty["matched"] == 0 and empty["after"]["p95"] is None
    assert empty["after"]["a8"]["status"] == "not_evaluable"


@pytest.mark.parametrize("profile,seed", [("soft", 1726438302), ("broad_moffat", 1726438301)])
def test_soft_comparison_counts_only_additional_widths(profile, seed):
    field = dict(study.variants(seed, soft_reference=True))[profile]
    trial = study.evaluate(field, soft_reference=True)
    assert trial["changes"]
    assert all(3.2 < x["reference"] <= 4.25 for x in trial["changes"])
    assert any(abs(x["before"]) > .5 and abs(x["after"]) < .2 for x in trial["errors"])
    assert trial["arms"]["before"]["accepted"] == trial["arms"]["after"]["accepted"]


def test_soft_reference_retains_compact_correction_on_a_mixed_field():
    field = dict(study.variants(1726437809))["mixed"]
    result = study.evaluate(field, soft_reference=True)
    assert not result["changes"]
    assert result["arms"]["before"] == result["arms"]["after"]
