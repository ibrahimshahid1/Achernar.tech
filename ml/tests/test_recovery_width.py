"""Deterministic support and isolation checks for the development width arm."""

from collections import Counter

import numpy as np
import pytest

from ml.eval.bge import coarse_sweeps as scenes, recovery_width as width


def _field():
    y, x = np.indices((96, 128))
    rng = np.random.default_rng(6)
    images = []
    for sigma in (1., 1., 2., 2., 3., 3.):
        data = 400. + .08*x - .10*y + rng.normal(0., 2., x.shape)
        for cy, cx in ((36.2, 29.2), (38.3, 93.4), (70.3, 61.1)):
            data += 1800. * np.exp(-((x-cx)**2 + (y-cy)**2)/(2*sigma**2)) / (2*np.pi*sigma**2)
        images.append(data)
    return np.array(images)


@pytest.mark.parametrize("registered", [False, True])
def test_persistent_stars_individual_exposures_and_independent_dropouts(registered):
    images = _field()
    result = width.measure_stage(images, [{} for _ in images], registered=registered)
    assert len(result["tracks"]) == 3
    radii = [r["hfr"] for r in result["frames"]]
    assert all(r["star_count"] == 3 for r in result["frames"])
    assert max(radii[:2]) < min(radii[2:4])
    assert max(radii[2:4]) < min(radii[4:])
    images[-1] = 400.
    result = width.measure_stage(images, [{} for _ in images], registered=registered)
    assert result["frames"][0]["hfr"] is not None
    assert result["frames"][-1]["hfr"] is None
    assert result["frames"][-1]["star_count"] == 0


@pytest.mark.parametrize("registered", [False, True])
def test_masked_or_nonfinite_pixel_values_never_vote(registered):
    images = _field()
    bad = np.zeros_like(images[0], dtype=bool)
    bad[:, 31] = True
    masks = [{"detector": bad}] + [{} for _ in images[1:]]
    expected = width.measure_stage(images, masks, registered=registered)
    assert len(expected["tracks"]) >= 2
    assert expected["valid_pixels"] == int((~bad).sum())
    for value in (1e9, np.nan, -1e8):
        images[:, bad] = value
        result = width.measure_stage(images, masks, registered=registered)
        assert result == expected
        assert np.all(np.isnan(images[:, bad]) if np.isnan(value) else images[:, bad] == value)


def test_flat_frame_mask_geometry_and_saturation_fail_closed():
    images = np.zeros((6, 64, 64))
    result = width.measure_stage(images, [{} for _ in images])
    assert all(r["reason"] == "invalid_noise" for r in result["frames"])
    with pytest.raises(ValueError):
        width.measure_stage(images, [{}])
    with pytest.raises(ValueError):
        width.measure_stage(images, [{"saturation": np.zeros((64, 65))} for _ in images])
    with pytest.raises(ValueError):
        width.measure_stage(images[:1], [{}])
    result = width.measure_stage(images, [{"saturation": np.ones_like(images[0])} for _ in images])
    assert result["valid_pixels"] == 0
    assert result["tracks"] == []


def test_a_single_impulsive_exposure_cannot_create_a_persistent_source():
    clean = _field()
    images = np.random.default_rng(22).normal(400., 1., clean.shape)
    images[0] = clean[0] * 3.
    result = width.measure_stage(images, [{} for _ in images])
    assert result["tracks"] == []
    assert all(r["hfr"] is None for r in result["frames"])


@pytest.mark.parametrize("name", ["moffat_weak", "moffat_masked_crossing", "starless_masked_crossing"])
@pytest.mark.parametrize("registered", [False, True])
def test_development_scene_central_grid(name, registered):
    exposures = [scenes.render_frame(scenes.FAMILIES[name], scenes.SEEDS[0], "coarse", x, i)
                 for x in scenes.grid(10000, 50) for i in range(scenes.EXPOSURES)]
    measured = width.measure_stage([e.image for e in exposures], [e.masks for e in exposures],
                                   registered=registered)
    valid = Counter(r["reason"] for r in measured["frames"])
    if name.startswith("starless"):
        assert measured["tracks"] == []
        assert valid == {"few_tracks": 21}
        assert measured["rejected"].get("profile_mismatch", 0) >= 1
    else:
        assert valid[None] >= 15
        assert len(measured["tracks"]) >= 2
        centers = scenes.case_layout(scenes.FAMILIES[name], scenes.SEEDS[0])[1]
        for t in measured["tracks"]:
            assert np.linalg.norm(centers - [t["x"], t["y"]], axis=1).min() < 2.


def test_flux_prior_excludes_current_frame_for_each_star():
    scores = np.array([[[4., 7.], [2., 5.]], [[8., 5.], [6., 2.]], [[6., 4.], [3., 7.]]])
    gain = np.array([[2., 1.], [3., 2.]])
    reference, precision = width._flux_prior(scores, gain)
    scores[0] = [[300., 1.], [400., 2.]]
    shifted, new_precision = width._flux_prior(scores, gain)
    np.testing.assert_allclose(reference[0], shifted[0])
    np.testing.assert_allclose(precision[0], new_precision[0])
    assert not np.allclose(reference[1:], shifted[1:])
    assert np.all(precision > 0.)


def test_tracking_prior_cannot_substitute_for_signal_in_individual_exposure():
    scores = np.zeros((3, len(width.RADII)))
    scores[0, 15] = 30.  # only a single star in this frame
    curve = np.zeros(len(width.RADII))
    curve[15] = 10000.
    result = width._measure(scores, curve)
    assert result["hfr"] is None and result["star_count"] == 0
    assert result["reason"] == "low_support"
