"""Analytic checks for the offline paired aperture experiment."""

import math

import numpy as np
import pytest

from ml.eval.bge import aperture_shapes as ap
from ml.labels.psf_measure import rust_compute_hfr_with_sky


PROFILES = {p.name: p for p in ap.PROFILES}


@pytest.mark.parametrize("center,fraction", [((8., 8.), 1.), ((7.85, 8.5), 1.), ((-.5, -.5), .25)])
def test_uniform_disk_areas_and_crop_edge(center, fraction):
    disk = ap._SignedDisk(np.ones((17, 17)), *center)
    r = 5.15
    hfr, flux = disk.half(r)
    assert flux == pytest.approx(fraction * math.pi * r**2, abs=1e-10)
    assert hfr == pytest.approx(r / math.sqrt(2), abs=ap.RADIUS_TOL)


def test_signed_growth_uses_first_crossing():
    # Half the final flux is crossed inside the central pixel, then the
    # negative ring removes it again. A monotone root search can miss this.
    image = np.zeros((25, 25))
    image[12, [12, 15, 19]] = (100., -90., 120.)
    hfr, flux = ap._SignedDisk(image, 12., 12.).half(10.)
    assert flux == 130.
    assert hfr == pytest.approx(math.sqrt(.65 / math.pi), abs=ap.RADIUS_TOL)


def test_zero_whole_pixel_radius_and_fixed_edge():
    crop = np.zeros((33, 33))
    crop[1, 1] = 10.
    result = ap.paired_hfr(crop, 0., 1.)
    assert result["center_xy"] == [1., 1.]
    assert result["whole"]["hfr_px"] == 0.
    assert result["whole"]["reason"] == "nonpositive_radius"
    assert result["first_aperture_px"] == 15.5
    assert result["fractional"]["aperture_px"] == 6.
    assert result["fractional"]["clipped"]
    assert result["fractional"]["hfr_px"] == pytest.approx(math.sqrt(.5 / math.pi), abs=ap.RADIUS_TOL)


@pytest.mark.parametrize("maps", [False, True])
def test_signed_two_pass_whole_reference_and_fixed_aperture(maps):
    y, x = np.indices((40, 50))
    sky = 500. + .03*x if maps else 500.
    sigma = np.full_like(x, 2., dtype=float) if maps else 2.
    crop = sky + 100*np.exp(-((x - 23.7)**2 + (y - 19.4)**2) / 7) + np.sin(x*y)
    result = ap.paired_hfr(crop, sky, sigma, fixed_aperture_check=True)
    expected = rust_compute_hfr_with_sky(crop, level=sky, sigma=sigma)
    assert result["whole"]["hfr_px"] == expected
    assert result["whole"]["aperture_px"] != result["fractional"]["aperture_px"]
    disk = ap._SignedDisk(crop.astype(np.float32).astype(float) - np.float32(sky),
                          *result["center_xy"])
    hfr, _ = disk.half(result["whole"]["aperture_px"])
    assert result["fractional_at_whole_aperture_px"] == hfr


def test_refusals_preserve_both_denominators():
    sky = np.zeros((32, 32))
    noise = np.ones_like(sky)
    bad_noise = noise.copy()
    bad_noise[0, 0] = 0.
    negative = -noise.copy()
    negative[16, 16] = 4.
    for crop, sigma, reason in [
        (noise, bad_noise, "invalid_sky_or_noise"),
        (noise, noise[:-1], "invalid_geometry"),
        (noise, noise, "no_positive_core"),
        (negative, noise, "first_nonpositive_flux"),
        (np.full_like(noise, np.nan), noise, "nonfinite_crop"),
    ]:
        result = ap.paired_hfr(crop, sky, sigma)
        for key in ap.ARMS:
            assert result[key]["reason"] == reason
            assert result[key]["hfr_px"] is None


def test_truth_is_independent_of_pixel_apertures():
    # Circular optical truth is analytic, including light outside the crop.
    g = PROFILES["gaussian_undersampled"]
    assert ap.optical_hfr(g) == pytest.approx(.5 * g.fwhm_px, abs=1e-10)
    m = PROFILES["moffat_wings"]
    expected = .5 * m.fwhm_px * math.sqrt((2**(1/(m.beta-1))-1) / (2**(1/m.beta)-1))
    assert ap.optical_hfr(m) == pytest.approx(expected, abs=1e-10)
    assert ap.optical_hfr(m, 15.) < ap.optical_hfr(m)
    assert .96 < ap.render(m, 16.25, 15.5).sum() < .99
    assert ap.optical_hfr(PROFILES["gaussian_oval_0"]) == ap.optical_hfr(PROFILES["gaussian_oval_33"])
    assert ap.optical_hfr(PROFILES["moffat_oval_0"]) == ap.optical_hfr(PROFILES["moffat_oval_72"])


@pytest.mark.parametrize("name", ["gaussian_oval_33", "moffat_steep", "moffat_oval_72", "spider_31"])
def test_flux_converges_under_independent_refinement(name):
    p = PROFILES[name]
    x, y = p.side/2 + .25, p.side/2 - .5
    base = ap.render(p, x, y)
    refined = ap.render(p, x, y, order=12)
    assert np.abs(base - refined).sum() < 1e-9
    assert base.min() >= 0.
    if p.family == "pupil":
        assert base.sum() == pytest.approx(1., abs=1e-10)
        yy, xx = np.indices(base.shape)
        assert (base * xx).sum() == pytest.approx(x, abs=1e-8)
        assert (base * yy).sum() == pytest.approx(y, abs=1e-8)


def test_broad_obstruction_first_aperture_truncates_then_expands_to_cap():
    p = PROFILES["large_hole_31"]
    row = next(ap.trials([p], [10], draws=1))
    assert row["first_aperture_px"] == 20.
    assert row["optical_fraction_at_first_aperture"] < .02
    for key in ap.ARMS:
        assert row[key]["aperture_px"] == 63.
        assert abs(row[key]["optical_error"]) < .01


def test_phase_sweep_reproducible_accounting_and_shared_geometry_bias():
    g = PROFILES["gaussian_undersampled"]
    rows = list(ap.trials([g], draws=1))
    assert list(ap.trials([g], [0], draws=1)) == rows[:4]
    assert len(rows) == 4 * len(ap.PHASES)
    ideal = [r for r in rows if r["condition"] == "ideal"]
    result = ap.summarize(ideal)
    assert result["paired"] == result["attempted"] == len(ap.PHASES)
    assert result["phase_sweeps"]["complete"] == 1
    assert result["sampled"]["fractional"]["median_absolute"] < .01
    assert result["optical"]["fractional"]["median_absolute"] > .1
    assert result["fixed_second_aperture"]["paired"] == len(ap.PHASES)
    # Exercise one-sided refusals, joint refusals and incomplete phase cells.
    for r, key in [(ideal[1], "whole"), (ideal[2], "fractional"),
                   (ideal[3], "whole"), (ideal[3], "fractional")]:
        r[key]["reason"] = "no_positive_core"
    result = ap.summarize(ideal)
    assert result["paired"] == len(ap.PHASES) - 3
    assert result["both_invalid"] == 1
    assert result["phase_sweeps"]["complete"] == 0
    for key in ap.ARMS:
        assert result[key]["only"] == 1
        assert result[key]["refused"] == {"no_positive_core": 2}
    for target in ["sampled", "optical"]:
        outcomes = result[target]
        assert sum(outcomes[k] for k in ("improved", "tied", "worsened")) == result["paired"]
        assert (outcomes["fractional"]["within_10pct"] - outcomes["whole"]["within_10pct"]
                == outcomes["gained_10pct"] - outcomes["lost_10pct"])
