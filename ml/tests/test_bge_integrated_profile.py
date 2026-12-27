"""Model, detector integration, support and accounting checks for the offline fit."""

import math

import numpy as np
import pytest

from ml.eval.bge import aperture_shapes as shapes
from ml.eval.bge import integrated_profile as fit


PROFILES = {p.name: p for p in shapes.PROFILES}


@pytest.mark.parametrize("beta", [None, 2.8])
def test_detector_integral_and_jacobian_against_independent_renderer(beta):
    # Analytic normal CDF over each square or higher-order Moffat quadrature.
    p = PROFILES["gaussian_undersampled" if beta is None else "moffat_compact"]
    cx, cy = 15.5, 16.25
    width = .5 * p.fwhm_px
    if beta is None:
        peak = math.log(2.) / (math.pi * width**2)
    else:
        peak = (beta - 1) * (2**(1 / beta) - 1) / (math.pi * width**2)
    params = [math.log(peak), cx, cy, -math.log(width), -math.log(width), 0.]
    if beta is not None:
        params.append(math.log(beta))
    y, x = np.indices((p.side, p.side))
    x = x.reshape(-1, 1) + fit._DX
    y = y.reshape(-1, 1) + fit._DY
    expected = shapes.render(p, cx, cy, order=12)
    signal, _ = fit._model(np.array(params), x, y)
    np.testing.assert_allclose(signal.reshape(expected.shape), expected, atol=5e-7, rtol=0.)
    # Nonzero shear verifies both centroid derivatives and width coupling.
    params[5] = .28
    _, jac = fit._model(np.array(params), x, y)
    eps = 1e-5
    for index, step in enumerate(eps * np.eye(len(params))):
        plus = fit._model(params + step, x, y)[0]
        minus = fit._model(params - step, x, y)[0]
        np.testing.assert_allclose(jac[:, index], (plus - minus)/(2 * eps), atol=2e-9, rtol=1e-7)


@pytest.mark.parametrize("name", [
    "gaussian_undersampled", "gaussian_oval_33", "moffat_steep", "moffat_wings", "moffat_oval_72",
])
def test_elliptical_optical_recovery_on_detector_integrated_pixels(name):
    p = PROFILES[name]
    y, x = np.indices((p.side, p.side))
    sky = (890. + .08 * x - .37 * y).astype(np.float32)
    sigma = np.full_like(sky, 2.)
    for cx, cy in [(15.5, 15.5), (16., 16.), (16.25, 15.75)]:
        source = shapes.render(p, cx, cy, order=12)
        result = fit.fit_profile(sky + 5000. * source, sky, sigma)
        assert result["reason"] is None
        assert result["model"] == p.family
        assert result["hfr_px"] == pytest.approx(shapes.optical_hfr(p), abs=1e-4)
        assert result["center_xy"] == pytest.approx([cx, cy], abs=1e-4)
        assert result["major_fwhm_px"] == pytest.approx(p.fwhm_px, abs=1e-4)
        assert result["axis_ratio"] == pytest.approx(p.axis_ratio, abs=1e-4)
        assert result["evaluations"] <= 64


def test_refuse_invalid_or_weak_data_instead_of_returning_a_fallback():
    sky = np.zeros((32, 32))
    noise = np.ones_like(sky)
    invalid = noise.copy()
    invalid[0, 0] = 0.
    y, x = np.indices(sky.shape)
    weak = 4 * np.exp(-.5 * ((x - 16)**2 + (y - 16)**2))
    displaced = 100 * np.exp(-.5 * ((x - 6)**2 + (y - 16)**2))
    for crop, level, sigma, expected in [
        (sky, sky, invalid, "invalid_sky_or_noise"),
        (sky, sky, noise[:-1], "invalid_geometry"),
        (sky[:20], 0., 1., "invalid_geometry"),
        (sky, 0., 1., "no_positive_core"),
        (sky, np.nan, 1., "invalid_sky_or_noise"),
        (np.full_like(sky, np.inf), 0., 1., "nonfinite_crop"),
        (weak, 0., 1., "weak_signal"),
        (displaced, 0., 1., "off_center_peak"),
    ]:
        result = fit.fit_profile(crop, level, sigma)
        assert result["reason"] == expected
        assert result["hfr_px"] is None


@pytest.mark.parametrize("name", ["gaussian_oval_33", "moffat_wings", "moffat_steep"])
def test_joint_plane_preserves_width_and_recovers_tilt_on_nonuniform_noise(name):
    profile = PROFILES[name]
    y, x = np.indices((profile.side, profile.side))
    center = profile.side // 2
    level = 850. + .25 * x
    slope = 62. + .7 * (x-center) - 1.3 * (y-center)
    noise = 3. + .25 * y
    data = 85000. * shapes.render(profile, center + .25, center - .5, order=12) + level
    baseline = fit.fit_profile(data, level, noise, sampled=True)
    joint = fit.fit_profile(data + slope, level, noise, sampled=True, fit_plane=True)
    assert baseline["reason"] is None and joint["reason"] is None
    assert "residual_plane" not in baseline
    assert joint["residual_plane"] == pytest.approx([62., .7, -1.3], abs=.001)
    for key in ("hfr_px", "sampled_hfr_px", "center_xy"):
        assert joint[key] == pytest.approx(baseline[key], abs=.0001)
    assert joint["fitted_snr"] < baseline["fitted_snr"]


def test_local_plane_cannot_make_a_star_from_a_bright_featureless_crop():
    level = np.full((32, 32), 1000.)
    result = fit.fit_profile(level + 90., level, np.ones_like(level), fit_plane=True)
    assert result["reason"] and result["hfr_px"] is None


@pytest.mark.parametrize("name", ["donut_12", "spider_31"])
def test_unsupported_pupil_is_not_a_compact_star(name):
    p = PROFILES[name]
    source = shapes.render(p, p.side/2, p.side/2 - .25)
    result = fit.fit_profile(200000 * source, 0., 6.)
    assert result["reason"] == "off_center_peak"
    assert result["hfr_px"] is None


def test_asymmetric_profile_can_have_model_bias_despite_a_successful_fit():
    p = PROFILES["asymmetric_tail"]
    source = shapes.render(p, 16.25, 15.75)
    result = fit.fit_profile(4500 * source, 0., 6.)
    assert result["reason"] is None
    assert result["hfr_px"] < .96 * shapes.optical_hfr(p)
    assert math.dist(result["center_xy"], [16.25, 15.75]) > .1


def test_replay_and_fallback_keep_original_denominators():
    p = PROFILES["gaussian_undersampled"]
    rows = list(fit.trials([p], [0, 1, 2], draws=1))
    reference = list(shapes.trials([p], [0, 1, 2], draws=1))
    for row, original in zip(rows, reference, strict=True):
        assert {k: row[k] for k in original} == original
    ideal = [r for r in rows if r["condition"] == "ideal"]
    # Simulate a fit refusal and a reference refusal on different crops.
    ideal[0]["fit"].update(reason="weak_signal", hfr_px=None)
    ideal[1]["whole"].update(reason="first_nonpositive_flux", hfr_px=None)
    report = fit.summarize(ideal)
    assert report["attempted"] == 3
    assert report["valid"] == {"whole": 2, "fractional": 3, "fit": 2}
    assert report["joint"] == 1
    assert report["refused"] == {"weak_signal": 1}
    assert report["joint_phase"]["complete"] == 0
    for arm in shapes.ARMS:
        fallback = report["fallback"][arm]
        assert fallback["eligible"] == report["valid"][arm]
        assert fallback["kept_reference"] == 1
        assert fallback["remeasured"] == report["valid"][arm] - 1
    none = fit.summarize([ideal[0]])
    assert none["joint"] == 0
    assert none["optical"]["fit"] is None
    assert none["fallback"]["whole"]["optical"]["whole"] == none["fallback"]["whole"]["optical"]["fit"]
