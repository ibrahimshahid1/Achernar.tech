from dataclasses import dataclass

import numpy as np
import pytest

from ml.eval.bge import glow_calibration as glow
from ml.eval.bge import python_methods as pm


def field(seed=8101):
    y, x = np.indices((160, 192), dtype=float)

    def spot(cx, cy):
        return 160 * np.exp(-0.5 * (((x - cx) / 25) ** 2 + ((y - cy) / 18) ** 2))

    rng = np.random.default_rng(seed)
    dark = spot(83, 74) * 0.75
    a, b = (512 + dark + rng.normal(0, 2.5, x.shape) for _ in range(2))
    background = 1000 + 0.10 * x - 0.05 * y + spot(95, 66)
    noise = rng.normal(0, 10, x.shape)
    return a, b, background, noise, np.zeros(x.shape, dtype=bool)


def test_split_calibration_corrects_amplitude_and_registration():
    a, b, truth, noise, bad = field()
    pattern = glow.dark_pattern(a, b, bad)
    assert pattern is not None
    image = truth + noise
    bad[20:29, 55:67] = True
    image[bad] = 1e8
    level, correction, report = glow.fit_level(image, bad, pattern)

    assert report["reason"] == "dark_and_plane"
    assert report["amplitude"] == pytest.approx(4 / 3, abs=.035)
    assert report["shift_xy"] == pytest.approx([12, -8], abs=.35)
    assert np.sqrt(np.mean((level[~bad] - truth[~bad]) ** 2)) < 0.65
    assert np.all(correction[bad] == 0)
    assert np.all(image[bad] == 1e8)


def test_dark_only_signal_cannot_force_science_subtraction():
    a, b, _, noise, bad = field()
    pattern = glow.dark_pattern(a, b, bad)
    level, correction, report = glow.fit_level(1000 + noise, bad, pattern)
    assert report["reason"] == "plane"
    assert correction is None
    assert np.sqrt(np.mean((level - 1000) ** 2)) < 0.30
    assert glow.dark_pattern(a, b[:, ::-1], bad) is None
    assert glow.dark_pattern(np.ones_like(a), np.ones_like(b), bad) is None


def test_ridge_and_missing_local_support_decline():
    a, b, truth, noise, bad = field()
    pattern = glow.dark_pattern(a, b, bad)
    _, x = np.indices(truth.shape, dtype=float)
    image = 1000 + noise + 170 * np.exp(-0.5 * ((x - 107) / 12) ** 2)
    level, correction, report = glow.fit_level(image, bad, pattern)
    assert (level, correction, report["reason"]) == (None, None, "unsupported_residual")
    bad[45:117, 38:91] = True
    pattern = glow.dark_pattern(a, b, bad)
    assert pattern is not None
    level, correction, report = glow.fit_level(truth + noise, np.zeros_like(bad), pattern)
    assert (level, correction, report["reason"]) == (None, None, "unsupported_residual")


def test_replacement_keeps_exact_noise_and_detector_exclusions():
    @dataclass
    class Spatial:
        background_map: np.ndarray
        invalid_mask: np.ndarray

    original = np.arange(40, dtype=np.float32).reshape(5, 8)
    invalid = np.zeros_like(original, dtype=bool)
    invalid[2, 4] = True
    detector = np.zeros_like(invalid)
    detector[1, 7] = True
    rms = np.full_like(original, 10.0)
    base = pm.BackgroundEstimate("current", "completed", "measured", "measured", [], {}, "",
                                 spatial=True, back=original, rms=rms,
                                 spatial_background=Spatial(original, invalid))
    updated = glow.replace_level(base, original + 20, detector)
    assert updated.rms is rms
    assert updated.spatial_background.invalid_mask is invalid
    assert updated.spatial_background.background_map is updated.back
    np.testing.assert_array_equal(updated.back, np.where(invalid | detector, original, original + 20))
    assert glow.replace_level(base, None, detector) is base


def test_rejects_mismatched_science_or_dark_inputs():
    a, b, truth, noise, bad = field()
    with pytest.raises(ValueError, match="Boolean"):
        glow.dark_pattern(a, b, bad.astype(np.uint8))
    with pytest.raises(ValueError, match="Boolean"):
        glow.fit_level(truth + noise, bad[:-1])
    with pytest.raises(ValueError, match="grids differ"):
        glow.fit_level((truth + noise)[:-1], bad[:-1], glow.dark_pattern(a, b, bad))
