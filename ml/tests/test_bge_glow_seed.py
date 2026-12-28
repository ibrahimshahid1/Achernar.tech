from unittest.mock import patch

import numpy as np

from ml.eval.bge import glow_seed, glow_seed_study, scenarios


def test_mask_normalized_proposals_respect_a_full_detector_reflection():
    shape = (225, 450)
    x, y = 224.25, 113.70
    pupil = scenarios._pupil_psf(40., .30, 1.45, 4, .012, .23, .18, .39, (.7, -.85))
    scene, _ = scenarios.add_stars(shape, [(x, y, 360_000., pupil)])
    image = scene + np.random.default_rng(146).normal(0, 10, shape)
    bad = np.zeros(shape, dtype=bool)
    bad[65:162, 195:208] = True
    peers = [dict(x=a, y=b, r=40.) for a, b in ((71, 95), (370, 125), (80, 176))]
    fitted, _ = glow_seed.proposals(image, bad, peers)
    mirrored_peers = [dict(p, x=shape[1] - 1 - p["x"]) for p in peers]
    reflected, _ = glow_seed.proposals(image[:, ::-1], bad[:, ::-1], mirrored_peers)
    assert len(fitted) == len(reflected) == 1
    assert fitted[0]["seed"] == reflected[0]["seed"] == "mask_normalized"
    np.testing.assert_allclose([fitted[0]["x"], fitted[0]["y"], fitted[0]["r"]], [x, y, 40.], atol=.5)
    np.testing.assert_allclose([fitted[0]["x"], fitted[0]["y"], fitted[0]["r"]],
                               [shape[1] - 1 - reflected[0]["x"], reflected[0]["y"], reflected[0]["r"]], atol=.12)


def test_frozen_proposals_skip_fallback_and_blank_stays_empty():
    shape = (215, 395)
    noise = np.random.default_rng(144).normal(0, 10, shape)
    bad = np.zeros(shape, dtype=bool)
    bad[60:159, 170:183] = True
    peers = [dict(x=a, y=100., r=40.) for a in (58., 112., 335.)]
    assert glow_seed.proposals(noise, bad, peers)[0] == []
    expected = [dict(x=200., y=100., r=40.)], 2
    with patch.object(glow_seed, "FROZEN_PROPOSER", return_value=expected), patch.object(glow_seed, "proposals") as fallback:
        assert glow_seed.fallback(noise, bad, peers) == expected
        fallback.assert_not_called()


def test_reflected_study_mask_preserves_pixels_and_vertical_geometry():
    original = np.zeros((120, 300), dtype=bool)
    original[20:100, 167:180] = True
    expected = np.zeros_like(original)
    expected[20:100, 121:134] = True
    np.testing.assert_array_equal(glow_seed_study.reflected_mask(original, "right"), expected)
    np.testing.assert_array_equal(glow_seed_study.reflected_mask(expected, "left"), original)


def test_sector_pooling_measures_valid_edges_without_requiring_every_ray_to_be_strong():
    x, y, radius = 120.1, 99.4, 40.
    shape = (200, 240)
    psf = scenarios._pupil_psf(radius, .30, 1.6, 4, .01, .27, .10, .2, (.6, .7))
    raw, _ = scenarios.add_stars(shape, [(x, y, 82_000., psf)])
    image = np.asarray(raw + np.random.default_rng(197).normal(0, 10, shape), dtype=np.float32)
    bad = np.zeros(shape, dtype=np.float32)
    bad[52:148, 91:104] = 1
    image[bad != 0] = 1e7
    candidate = glow_seed._sector_geometry(image, bad, 10., 117., 100., radius)
    assert candidate is not None
    np.testing.assert_allclose(candidate[:3], (x, y, radius), atol=2.0)
    blank = np.random.default_rng(199).normal(0, 10, shape).astype(np.float32)
    assert glow_seed._sector_geometry(blank, bad, 10., 117., 100., radius) is None


def test_five_pixel_rescue_is_unique_and_only_after_independent_motion():
    first = [dict(x=x, y=110., r=40., hfr_px=29.) for x in (100., 230., 360.)]
    second = [dict(x=x-44., y=112., r=40., hfr_px=29.) for x in (100., 230., 360., 510.)]
    bad = np.zeros((250, 680), dtype=bool)
    bad[70:155, 526:539] = True
    provisional = dict(x=514., y=110., r=40., seed="mask_normalized", association_bound_px=5.)
    legacy = dict(x=514., y=110., r=40.)
    key = (first, second, bad, (-44., 2.), 2.5)
    old, _, _ = glow_seed.recover(*key, [legacy], measure_width=False)
    new, _, _ = glow_seed.recover(*key, [provisional], measure_width=False)
    ambiguous, _, _ = glow_seed.recover(*key, [provisional, dict(provisional, x=507.)], measure_width=False)
    assert old["accepted"] and new["accepted"] and ambiguous["accepted"]
    assert old["masked_hypotheses"] == ambiguous["masked_hypotheses"] == []
    assert new["masked_hypotheses"] == [3]
