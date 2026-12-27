"""Tests for the standalone large-pupil hypothesis and station contrast."""

from dataclasses import replace

import numpy as np
import pytest

from ml.eval.bge import pupil_search as pupil
from ml.eval.bge import pupil_study as study
from ml.eval.bge import python_methods, scenarios, smooth_study


def test_broad_glow_pupils_and_masked_support():
    raw = scenarios.mesh_study_fields(1726438701)[-1]
    frame = dict(smooth_study.changed_illumination(raw))["glow"]
    bad = python_methods.variant_unusable_mask(frame.image, frame.masks)
    p, n = pupil.detect(frame.image, bad)
    scored = study.audit(frame, p)
    assert n >= len(p) >= 3
    assert scored["matched"] == len(p)
    assert all(abs(row[3]) <= 0.10 for row in scored["width"])
    # Mask the inner hole, well away from the bright rim.
    masked = bad.copy()
    for item in p:
        masked[round(item["y"]), round(item["x"])] = True
    again, _ = pupil.detect(frame.image, masked)
    assert set(scored["ids"]).isdisjoint(study.audit(frame, again)["ids"])
    with pytest.raises(ValueError, match="Development"):
        study.analyze("glow", replace(frame, metadata={"split": "reserved"}))


def test_rejects_masked_pixel_even_in_bilinear_outer_search():
    y, x = np.indices((136, 136))
    radius = np.hypot(x - 68, y - 68)
    data = 300 * np.exp(-0.5 * ((radius - 15) / 7) ** 8)
    bad = np.zeros_like(data, bool)
    assert pupil._measure(data, bad, 1.0, 68.0, 68.0, 24.0) is not None
    # At 82.5 degrees the provisional rim reaches (72.26, 100.32).
    # Row 101 contributes to interpolation, never as the nearest pixel.
    bad[101, 72] = True
    assert pupil._measure(data, bad, 1.0, 68.0, 68.0, 24.0) is None


def test_invalid_or_flat_field():
    z = np.zeros((133, 133))
    mask = np.zeros_like(z, bool)
    with pytest.raises(ValueError):
        pupil.detect(z, z)
    with pytest.raises(ValueError):
        pupil.detect(z, mask[:25])
    for image in (z, z + np.nan, z + 10.0):
        assert pupil.detect(image, mask) == ([], 0)
    assert pupil.detect(z, ~mask) == ([], 0)


def test_station_contrast_rejects_static_patterns_but_has_no_identity_evidence():
    results = {r["group"]: r for r in study.compare_stations(1726439181)}
    assert results["shrink"]["decision"]["shift_px"] < -1
    assert results["grow"]["decision"]["shift_px"] > 1
    assert results["same"]["status"] == results["static_shell"]["status"] == "declined"
    # The expanding nonstellar control is deliberately indistinguishable.
    assert results["moving_shell"]["status"] == "false"


def test_two_station_consensus_and_geometry():
    def peaks(*widths):
        return [{"x": 100.0 * i, "y": 75.0, "hfr_px": w} for i, w in enumerate(widths)]

    base = peaks(15, 15, 15, 15)
    assert pupil.change(base, peaks(18, 18))["reason"] == "insufficient_matches"
    assert pupil.change(base, peaks(16, 16, 14, 14))["reason"] == "inconsistent"
    assert pupil.change(base, peaks(15, 16, 15, 15))["reason"] == "small_change"
    result = pupil.change(base, peaks(20, 20, 20, 10)[::-1])
    assert result["agreeing"] == 3 and result["shift_px"] == 5
    with pytest.raises(ValueError, match="Repeated"):
        pupil.change(base + base[:1], base)
    for v in (np.nan, np.inf, -1.0, 0.0):
        with pytest.raises(ValueError, match="Invalid"):
            pupil.change(base, peaks(v))
