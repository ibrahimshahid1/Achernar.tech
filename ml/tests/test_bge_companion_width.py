"""Check shared-aperture measurements and atomic subtraction guards."""

from types import SimpleNamespace

import numpy as np
import pytest

from ml.eval.bge import companion_width as width


def _aperture(values):
    xy = np.arange(len(values), dtype=float)
    return width.Aperture(xy, xy, xy, np.asarray(values, dtype=float))


def _model(light, x=5.0):
    candidate = SimpleNamespace(x=x, y=3.0, radius=18.0, flux_adu=1.0)
    template = SimpleNamespace(evaluate=lambda *args: np.asarray(light, dtype=float))
    return SimpleNamespace(candidate=candidate, template=template)


def test_half_flux_and_flux_use_same_pixels_for_both_images():
    mask = _aperture([0, 10, 10, 10, 10])
    old = mask.measure(mask.values)
    corrected = mask.measure(mask.values - mask.model_light(_model([0, 0, 0, 0, 4])))
    assert old == width.Photometry(40.0, 2.0)
    assert corrected.flux == pytest.approx(36.0)
    assert corrected.hfr == pytest.approx(1.8)
    assert np.array_equal(mask.values, [0, 10, 10, 10, 10])


def test_without_corroboration_both_original_measurements_are_preserved():
    apertures = (_aperture([0, 10, 10, 10, 10]), _aperture([0, 10, 10, 10, 10]))
    p = _model([0, 0, 0, 0, 4])
    old = width._measure(apertures)
    assert width.select(apertures, None, (p, p)) == (old, "companion_support")
    shifted = _model([0, 0, 0, 0, 4], x=7.0)
    assert width.select(apertures, (p, p), (p, shifted)) == (old, "companion_disagreement")


def test_endpoint_and_trend_checks_retain_both_measurements():
    apertures = (_aperture([0, 10, 10, 10, 10]), _aperture([0, 10, 10, 10, 10]))
    old = width._measure(apertures)
    left = _model([0, 8, 0, 0, 0])
    right = _model([0, 0, 0, 0, 8])
    assert width.select(apertures, (left, right), (left, right)) == (old, "trend_change")
    excessive = _model([0, 10, 0, 0, 0])
    assert width.select(apertures, (left, excessive), (left, excessive)) == (old, "endpoint_change")


def test_small_corroborated_subtraction_changes_both_flux_measurements():
    apertures = (_aperture([0, 10, 10, 10, 10]), _aperture([0, 10, 10, 10, 10]))
    p = _model([0, 0, 0, 0, 4])
    observed, reason = width.select(apertures, (p, p), (p, p))
    assert reason == "accepted"
    assert observed == (width.Photometry(36.0, 1.8),)*2
