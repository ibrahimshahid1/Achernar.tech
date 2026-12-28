"""Tests for fractional width, centering and separate photometry."""

from dataclasses import replace

import numpy as np
import pytest

from ml.eval.bge import companion_precision as precision
from ml.eval.bge import companion_width as width
from ml.eval.bge import scenarios as sc


def _patch(center=(17.2, 18.7), true_center=(17.2, 18.7), sigma=3.0):
    y, x = np.indices((39, 40))
    stamp = sc.render_gaussian(*true_center, sigma, 15000)
    raw = np.zeros(x.shape)
    sc._paste(raw, stamp)
    return precision.Patch(x, y, raw, np.zeros(x.shape, dtype=bool), np.zeros(x.shape), center, 12.0), stamp


def test_fractional_matches_exact_circle_integration_for_subpixel_center():
    patch, stamp = _patch()
    result = precision.evaluate(patch, patch.raw, patch.center, fractional=True)
    radius, _ = sc.numerical_hfr(stamp, *patch.center, patch.aperture)
    assert result.hfr == pytest.approx(radius, abs=2e-6)
    assert result.flux == pytest.approx(sc.enclosed_flux(stamp, *patch.center, patch.aperture))


def test_centroid_refinement_recovers_known_center_without_truth_input():
    patch, _ = _patch(center=(17.6, 18.3), true_center=(17.2, 18.7))
    observed = precision.centroid(patch, patch.raw)
    assert observed == pytest.approx((17.2, 18.7), abs=0.03)


def test_mask_touching_fractional_circle_requires_refusal():
    patch, _ = _patch(center=(18.3, 18.0))
    mask = patch.bad.copy()
    mask[18, 6] = True  # center is outside, while the pixel edge intersects
    masked = replace(patch, bad=mask)
    assert precision.evaluate(masked, masked.raw, masked.center, fractional=True) is None


def test_separate_keeps_subtracted_flux_and_accepts_only_paired_widths():
    raw = (width.Photometry(100, 13), width.Photometry(105, 16))
    photometry = (width.Photometry(91, 12.8), width.Photometry(95, 15.8))
    estimates = (width.Photometry(101, 13.1), width.Photometry(106, 16.1))
    result, reason = precision.separate(raw, photometry, estimates)
    assert result == (width.Photometry(91, 13.1), width.Photometry(95, 16.1))
    assert reason == "fractional_raw_width"
    fallback, reason = precision.separate(raw, photometry, (estimates[0], None))
    assert fallback == (width.Photometry(91, 13), width.Photometry(95, 16))
    assert reason == "original_width"


def test_shifted_centroid_widths_fall_back_as_a_pair_if_trend_disagrees():
    raw = (width.Photometry(100, 13), width.Photometry(105, 16))
    photometry = (width.Photometry(91, 12.8), width.Photometry(95, 15.8))
    estimates = (width.Photometry(100, 12.65), width.Photometry(102, 16.35))
    result, reason = precision.recentered(raw, photometry, estimates)
    assert result == (width.Photometry(91, 13), width.Photometry(95, 16))
    assert reason == "trend_change"
