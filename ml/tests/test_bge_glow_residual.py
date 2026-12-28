import numpy as np
import pytest

from ml.eval.bge import glow_residual, pupil_search, scenarios


def _broad(x=77.4, y=73.6):
    psf = scenarios._pupil_psf(40., .31, 1.6, 4, .012, .25, .31, .71, (2.4, -1.7))
    image, truth = scenarios.add_stars((150, 166), [(x, y, 360_000., psf)])
    return image, truth[0]


def test_broad_hfr_uses_a_photocenter_separate_from_the_rim_center():
    image, q = _broad()
    bad = np.zeros(image.shape, dtype=bool)
    geometry = glow_residual.recenter(image, bad, 10., q.x + 3., q.y - 3., 39.)
    assert geometry[:3] == pytest.approx((q.x, q.y, 40.), abs=.32)
    candidate = glow_residual.aperture(image, bad, 10., geometry)
    truth_center = scenarios.stamp_centroid(scenarios.render_psf(q.psf, q.x, q.y, q.flux))
    assert candidate["photocenter_xy"] == pytest.approx(truth_center, abs=.20)
    assert np.linalg.norm(np.asarray(truth_center) - [q.x, q.y]) > 3
    assert candidate["hfr_px"] == pytest.approx(q.hfr_true_px, abs=.20)


def test_small_invalid_patch_never_contributes_to_precise_photometry():
    image, q = _broad()
    bad = np.zeros(image.shape, dtype=bool)
    assert pupil_search._measure(image, bad, 10., q.x, q.y, 40.) is not None
    bad[73:77, 105:110] = True
    assert pupil_search._measure(image, bad, 10., q.x, q.y, 40.) is None
    image[bad] = 1e8
    geometry = glow_residual.recenter(image, bad, 10., q.x, q.y, 40.)
    candidate = glow_residual.aperture(image, bad, 10., geometry)
    assert 0 < candidate["lost_area"] < .015
    assert candidate["hfr_px"] == pytest.approx(q.hfr_true_px, abs=.25)
    bad[30:118, 85:100] = True
    assert glow_residual.aperture(image, bad, 10., geometry) is None


def test_partial_rim_sampling_near_edge_retains_a_supported_aperture():
    image, q = _broad(x=44.7)
    bad = np.zeros(image.shape, dtype=bool)
    geometry = glow_residual.recenter(image, bad, 10., 44., q.y, 40.)
    assert geometry[:3] == pytest.approx((q.x, q.y, 40.), abs=.35)
    measured = glow_residual.aperture(image, bad, 10., geometry)
    assert measured["hfr_px"] == pytest.approx(q.hfr_true_px, abs=.20)


def test_guarded_photometry_preserves_identities_and_refuses_incompatible_widths():
    left = dict(x=90., y=100., r=40., hfr_px=29.)
    right = dict(x=190., y=100., r=40., hfr_px=29.)
    fixed = [dict(left, hfr_px=29.3, photocenter_xy=(94., 101.), lost_area=.01), dict(right, hfr_px=34.)]
    updated = glow_residual.replace_widths([left, right], fixed)
    assert updated[0]["x"] == left["x"] and updated[0]["y"] == left["y"]
    assert updated[0]["hfr_px"] == 29.3
    assert updated[1] is right
