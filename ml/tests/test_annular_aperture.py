"""Fixed-gate behavior of the offline annular aperture selector."""
import numpy as np
import pytest

from ml.eval.bge import annular_aperture as annular, aperture_shapes, scenarios


def _crop(stamp):
    crop = np.full((40, 40), 1000., dtype=np.float32)
    scenarios._paste(crop, stamp)
    return crop


def _ring():
    return _crop(scenarios.render_annulus(19.17, 20.24, 6.44, 2.254, 1.3, 350_000))


def test_broad_hollow_source_uses_same_fractional_measurement():
    crop = _ring()
    pair = aperture_shapes.paired_hfr(crop, 1000., 10.)
    original = pair["whole"]["hfr_px"]
    chosen = annular.selective_width(crop, 1000., 10., original, pair)
    assert chosen["applied"] and chosen["supported_sectors"] == 24
    assert chosen["hfr_px"] == pair["fractional"]["hfr_px"]
    assert annular.selective_width(crop, 1000., 10., original) == chosen


def test_broad_filled_gaussian_stays_on_accepted_width():
    crop = _crop(scenarios.render_gaussian(19.17, 20.24, 3.4, 350_000))
    pair = aperture_shapes.paired_hfr(crop, 1000., 10.)
    original = pair["whole"]["hfr_px"]
    assert original >= annular.MINIMUM_HFR
    chosen = annular.selective_width(crop, 1000., 10., original, pair)
    assert chosen["reason"] == "insufficient_hollow_evidence"
    assert not chosen["applied"] and chosen["hfr_px"] == original


def test_fractional_refusal_retains_accepted_width():
    crop = _ring()
    pair = aperture_shapes.paired_hfr(crop, 1000., 10.)
    original = pair["whole"]["hfr_px"]
    forced = dict(pair, fractional=dict(hfr_px=None,reason="first_nonpositive_flux"))
    chosen = annular.selective_width(crop, 1000., 10., original, forced)
    assert chosen["eligible"] and not chosen["applied"]
    assert chosen["reason"] == "fractional_refused" and chosen["hfr_px"] == original


def test_insufficient_angular_support_declines_a_bright_pair():
    y, x = np.indices((40, 40))
    crop = 1000 + 1500 * (np.exp(-((x-15)**2+(y-20)**2)/4) + np.exp(-((x-25)**2+(y-20)**2)/4))
    chosen = annular.classify_hollow(crop, 1000., 10., 5., (20.,20.))
    assert not chosen["eligible"] and chosen["supported_sectors"] < 18


def test_compact_and_invalid_targets_leave_widths_or_fail_explicitly():
    chosen = annular.selective_width(np.zeros((10, 10)), 0., 1., 1.7)
    assert chosen == dict(eligible=False, reason="small_or_unmeasured", hfr_px=1.7, applied=False)
    with pytest.raises(ValueError, match="accepted"):
        annular.selective_width(np.zeros((10, 10)), 0., 1., float("nan"))
