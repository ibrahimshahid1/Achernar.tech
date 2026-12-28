"""Tests for empirical pupil donor independence and station evidence."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.special import ndtr

from ml.eval.bge import companions
from ml.eval.bge import empirical_pupils as model
from ml.eval.bge import empirical_study as study


def _profile():
    d = model.DISTANCE
    angular = 1.0 + 0.14 * model.GX / np.maximum(d, 0.10)
    ring = (ndtr((1.01 - d) / 0.055) - ndtr((0.32 - d) / 0.055)) * angular
    return ring / (ring.sum() * model.GRID_STEP**2)


def _donors(radius, positions):
    source = _profile()
    return tuple(model.Donor(float(x), float(y), radius, source) for x, y in positions)


def _station(radius, *, shift=0.0, flux_ratio=0.09, seed=1):
    yy, xx = np.indices((240, 248))
    primary = 122.0 + shift, 119.0
    secondary = primary[0] + 17.1, primary[1] + 9.4
    profile = model.Template(_profile(), 0.74, ())
    data = (
        1100 + 0.08 * xx - 0.11 * yy
        + 540000.0 * profile.evaluate(xx, yy, primary, radius)
        + 540000.0 * flux_ratio * profile.evaluate(xx, yy, secondary, radius + 0.45)
        + np.random.default_rng(seed).normal(0, 10, xx.shape)
    )
    anchor = dict(x=primary[0], y=primary[1], r=radius, snr=20.0, hfr_px=0.74 * radius)
    exposure = companions.Exposure(data.astype(np.float32), np.zeros(data.shape, dtype=bool), [anchor], [])
    donors = _donors(radius, [(0, -15), (255, -15), (-33, 90), (283, 90), (0, 245), (255, 245)])
    return model.Station(exposure, [anchor], donors, 10.0), anchor, secondary


def test_templates_cross_fit_disjoint_peers_away_from_the_candidate():
    station, anchor, _ = _station(27)
    near = _donors(27, [(122, 119), (146, 126), (213, 119)])
    a, b = model.templates(replace(station, donors=station.donors + near), anchor)
    assert len(a.donor_centers) == len(b.donor_centers) == 3
    assert set(a.donor_centers).isdisjoint(b.donor_centers)
    assert set(a.donor_centers + b.donor_centers) == {(p.x, p.y) for p in station.donors}
    assert model.templates(replace(station, donors=station.donors[:-1] + near), anchor) is None


def test_radialized_control_uses_the_same_peers_without_directional_structure():
    station, anchor, _ = _station(27)
    empirical, _ = model.templates(station, anchor)
    symmetric, _ = model.templates(station, anchor, averaged=True)
    assert empirical.donor_centers == symmetric.donor_centers
    assert np.max(abs(empirical.image - empirical.image[:, ::-1])) > 0.06
    assert np.allclose(symmetric.image, symmetric.image[:, ::-1])
    assert (empirical.image.sum() * model.GRID_STEP**2) == pytest.approx(1.0)


def test_faint_companion_needs_independent_image_support_at_both_stations():
    first, a, sa = _station(26)
    second, b, sb = _station(30, shift=0.45, seed=2)
    detections, status = model.assess_pair(first, second, (a, b))
    assert status == "accepted"
    for record, target in zip(detections, (sa, sb), strict=True):
        assert np.hypot(record.x - target[0], record.y - target[1]) < 1.2
        assert record.flux_adu == pytest.approx(48600, rel=0.18)
    missing, b, _ = _station(30, shift=0.45, flux_ratio=0.0, seed=2)
    detections, status = model.assess_pair(first, missing, (a, b))
    assert detections is None
    assert status == "search_support"


def test_calibration_panel_preserves_the_exact_science_pixels():
    args = dict(seed=1726471201, index=6, radius=18, ratio=0.06, distance=0.65, kind="doublet")
    originals, truth = study.scene(**args, with_peers=False)
    panels, augmented_truth = study.scene(**args, with_peers=True)
    for (image, mask), (panel, panel_mask), frame, same in zip(originals, panels, truth, augmented_truth, strict=True):
        assert panel.shape[0] == image.shape[0] + 340
        assert np.array_equal(panel[:image.shape[0]], image)
        assert np.array_equal(panel_mask[:image.shape[0]], mask)
        assert frame.input_hashes() == same.input_hashes()
