"""Synthetic development checks for the experimental illumination and width study."""
from dataclasses import replace

import numpy as np
import pytest

from ml.eval.bge import aperture_shapes, integrated_profile, python_methods as pm
from ml.eval.bge import scenarios, smooth_sky as sky, smooth_study as study


def test_sampled_fit_scores_every_tile_and_keeps_small_inputs_exact(monkeypatch):
    rng = np.random.default_rng(58)
    x = np.linspace(-1, 1, 1024)
    basis = np.column_stack([np.ones_like(x), x, x*x])
    values = 900. + x - 10*x*x + rng.normal(0., .1, len(x))
    values[::23] -= 15.
    exact = sky._solve_tiles(basis, values, .1)
    monkeypatch.setattr(sky, "MAX_FIT_TILES", len(values))
    for full, expected in zip(sky._fit(basis, values, .1), exact, strict=True):
        np.testing.assert_array_equal(full, expected)
    monkeypatch.setattr(sky, "MAX_FIT_TILES", 256)
    coeff, errors, weights = sky._fit(basis, values, .1)
    assert len(weights) == len(errors) == len(values)
    np.testing.assert_allclose(errors, (values-basis @ coeff)/.1)
    assert np.all(weights[::23] == 0.)
    assert np.count_nonzero(errors < -3.) >= len(values[::23])
    np.testing.assert_array_equal(coeff, sky._fit(basis, values, .1)[0])
    assert sky._fit(np.ones_like(basis), values, .1) is None


def test_surface_recovers_odd_rectangular_image_without_masked_signal():
    rng = np.random.default_rng(500)
    y, x = np.indices((171, 209))
    level = 800. + .012*(x-90)**2 + .009*(y-52)**2
    pixels = (level+rng.normal(0, 3, level.shape)).astype(np.float32)
    pixels += 1500*np.exp(-((x-60)**2+(y-72)**2)/12)
    bad = np.zeros(level.shape, bool)
    bad[75, :] = True
    bad[:, 124] = True
    a, info = sky.illumination(pixels, bad)
    assert info["reason"] == "applied"
    assert a.dtype == np.float32 and a.shape == level.shape
    assert np.median(abs(a-level)) < .3
    pixels[bad] = np.nan
    b, _ = sky.illumination(pixels, bad)
    np.testing.assert_array_equal(a, b)


def test_rejects_unconstrained_regions_constant_sky_and_wrong_masks():
    rng = np.random.default_rng(23)
    image = rng.normal(20, 2, (192, 144))
    bad = np.zeros(image.shape, bool)
    assert sky.illumination(image, bad)[0] is None
    assert sky.illumination(image, ~bad)[1]["reason"] == "tile_support"
    assert sky.illumination(np.zeros_like(image), bad)[1]["reason"] == "no_scatter"
    assert sky.illumination(image[:24], bad[:24])[1]["reason"] == "small_frame"
    bad[48:96, 36:72] = True
    assert sky.illumination(image, bad)[1]["reason"] == "unconstrained_region"
    for invalid in (bad[:, 1:], bad.astype(int)):
        with pytest.raises(ValueError):
            sky.illumination(image, invalid)


def test_invalid_measurement_cannot_create_support():
    est = pm.BackgroundEstimate("test", "unsupported", "unavailable", "unresolved", [], {}, "")
    out, info = sky.adjust(None, None, est, [])
    assert out is est and info["reason"] == "unsupported"


def test_adjusted_maps_keep_local_noise_and_invalid_support():
    pytest.importorskip("sep")
    frame = scenarios.vignetting_radial()
    bad = np.zeros(frame.image.shape, bool)
    bad[:, 153] = True
    f = replace(frame, masks={"bad_pixel": bad})
    result = pm.run_python_method(sky.METHOD, f)
    est = result["estimate"]
    original = est.back.copy()
    new, info = sky.adjust(f.image, bad, est, result["measurement"]["candidates"])
    assert new is not est and info["reason"] == "applied"
    assert est.rms is new.rms and new.spatial_background.invalid_mask is est.spatial_background.invalid_mask
    assert new.spatial_background.background_map is new.back
    np.testing.assert_array_equal(est.back, original)
    np.testing.assert_array_equal(new.back[bad], original[bad])


def test_blended_compact_peak_recovers_without_replacing_accepted_stars():
    pytest.importorskip("sep")
    row = study.entry(scenarios.extended_emission())
    assert row["info"]["knots"] >= 1
    arms = row["arms"]
    assert arms["current"]["a8"]["completeness"] < arms["sampled"]["a8"]["completeness"]
    assert study.compare([row], "sampled")["failures"] == []
    assert len({arms[k]["accepted"] for k in ("fitted", "ring", "optical", "sampled")}) == 1


def test_a9_rejection_and_recovered_bias_are_both_reported():
    pytest.importorskip("sep")
    row = study.entry(scenarios.mesh_study_fields()[2])
    assert study.mesh_report([row], "current", (64,))["failures"]
    assert not study.mesh_report([row], "sampled", (64,))["failures"]
    assert study.mesh_report([row], "sampled", (128,))["comparisons"] == 0


def test_mesh_report_refuses_missing_nonfinite_or_duplicate_evidence():
    row = dict(name="sample", mesh=16, seed=10, arms={
        "v1": {"under": 1.}, "sampled": {"under": -.3}})
    expected = {("sample", 10, 16)}

    def report(rows):
        return study.mesh_report(rows, "sampled", (16,), expected=expected)

    assert report([row])["status"] == "passed"
    assert not study.complete_mesh_metrics([row], "sampled")
    row["arms"]["v1"]["rmse"] = row["arms"]["sampled"]["rmse"] = 1.
    assert study.complete_mesh_metrics([row], "sampled")
    assert report([])["status"] == "not_evaluable"
    assert report([dict(row, skipped=True)])["comparisons"] == 0
    with pytest.raises(ValueError, match="Repeated"):
        report([row, row])
    with pytest.raises(ValueError, match="Unexpected"):
        report([dict(row, seed=11)])
    row["arms"]["sampled"]["under"] = float("nan")
    assert not study.complete_mesh_metrics([row], "sampled")
    assert report([row])["status"] == "failed"
    assert report([row])["failures"][0]["candidate"] is None
    del row["arms"]["sampled"]
    assert report([row])["status"] == "failed"
    assert study.mesh_report([row], "sampled", (16,), expected=expected | {("other", 10, 16)})[
        "status"] == "failed"
    row["arms"]["v1"]["under"] = None
    assert report([row])["status"] == "not_evaluable"
    empty = study.entry(scenarios.build_scenario("zero_size"))
    assert empty["skipped"]
    assert study.compare([empty], "sampled")["status"] == "not_evaluable"


def test_global_fit_cannot_erase_a_local_ridge_correction(monkeypatch):
    pytest.importorskip("sep")
    f = scenarios.steep_ridge_background()
    bad = pm.variant_unusable_mask(f.image, f.masks)
    est = pm.run_python_method(sky.METHOD, f, {"bw": 64, "bh": 64})["estimate"]
    assert est.refinement["continuum_pixels"] > 0
    monkeypatch.setattr(sky, "illumination", lambda *_a, **_k: pytest.fail("Replaced local ridge"))
    new, info = sky.adjust(f.image, bad, est, [])
    assert new is est and info["reason"] == "preserved_continuum"
    after, reason = sky.residual_noise(f.image, bad, new, info)
    assert after is est and reason == "no_support"


def test_residual_noise_recovers_stars_under_gradient_without_inventing_new_sources():
    pytest.importorskip("sep")
    f = scenarios.curved_bowl(seed=1726433129)
    before = study.entry(f)
    after = study.entry(f, refit_noise=True)
    assert after["info"]["noise_fit"] == "refitted"
    assert after["arms"]["sampled"]["under"] == before["arms"]["sampled"]["under"]
    original = before["arms"]["sampled"]["a8"]
    repaired = after["arms"]["sampled"]["a8"]
    assert original["completeness"] < repaired["completeness"] == 1.
    assert repaired["false_detections_per_frame"] == 0
    assert before["noise"]["current"] == before["noise"]["sampled"]
    assert after["noise"]["sampled"]["n_pixels"] == after["noise"]["current"]["n_pixels"]
    assert after["noise"]["sampled"]["ratio_p95"] < 1.1
    assert after["noise"]["current"]["ratio_p95"] > 3


@pytest.mark.parametrize("seed", [1726433333, 1726433351])
def test_bright_peaks_do_not_swallow_faint_neighbors(seed):
    pytest.importorskip("sep")
    row = study.entry(scenarios.extended_emission(seed=seed), refit_noise=True)
    assert row["info"]["knots"] >= 1
    assert study.compare([row], "sampled")["status"] == "passed"


def test_regrouped_large_ring_reproduces_the_accepted_extent():
    pytest.importorskip("sep")
    frame = next(x for x in scenarios.mesh_study_fields() if x.id == "mesh_donut_r40")
    row = study.entry(frame, mesh=16, refit_noise=True)
    assert "whole_mismatch" not in row["info"]["widths"]
    assert row["arms"]["fitted"]["accepted"] == row["arms"]["sampled"]["accepted"]


def test_low_curvature_plane_ignores_excluded_samples_and_requires_coverage():
    rng = np.random.default_rng(731)
    y, x = np.indices((200, 213))
    truth = 2400.+.03*x-.05*y
    image = (truth+rng.normal(0., 3., truth.shape)).astype(np.float32)
    mask = (x == 93) | (y == 115)
    image[mask] = np.nan
    level, report = sky.illumination(image, mask, planar=True)
    assert report["reason"] == "applied" and report["plane"]
    assert np.isfinite(level).all() and np.abs(level-truth).mean() < .2
    image[mask] = 65535.
    np.testing.assert_array_equal(sky.illumination(image, mask, planar=True)[0], level)
    mask[100:155, 50:114] = True
    assert sky.illumination(image, mask, planar=True)[0] is None


def test_forbids_unapproved_inputs_before_measurement():
    f = scenarios.vignetting_radial()
    f.metadata["split"] = "other"
    with pytest.raises(ValueError, match="Development"):
        study.entry(f)


@pytest.mark.parametrize("name", ["gaussian_undersampled", "gaussian_oval_33", "moffat_steep", "moffat_wings"])
def test_model_spread_half_flux_has_sampled_and_optical_targets(name):
    p = next(p for p in aperture_shapes.PROFILES if p.name == name)
    cx, cy = 16.22, 15.7
    image = aperture_shapes.render(p, cx, cy, order=14)
    fit = integrated_profile.fit_profile(800.+5000*image, 800., 2., sampled=True)
    assert fit["reason"] is None
    assert fit["hfr_px"] == pytest.approx(aperture_shapes.optical_hfr(p), abs=1.e-4)
    # The separate renderer integrates a unit-total PSF, without renormalizing
    # a finite crop. Check measured enclosed light against half of that total.
    disk = aperture_shapes._SignedDisk(image, cx, cy)
    assert disk.flux_parts(fit["sampled_hfr_px"])[0] == pytest.approx(.5, abs=1.e-4)
    if name == "gaussian_undersampled":
        assert fit["sampled_hfr_px"] > fit["hfr_px"]
