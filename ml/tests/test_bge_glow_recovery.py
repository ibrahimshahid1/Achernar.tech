import numpy as np

from ml.eval.bge import glow_recovery
from ml.eval.bge import scenarios


def _catalog(points, shift=(0., 0.)):
    return [dict(x=x + shift[0], y=125. + shift[1], r=40., hfr_px=29.) for x in points]


def test_direction_prioritizes_observed_mask_clearance_and_mirrors_with_strip():
    bad = np.zeros((300, 700), dtype=bool)
    hidden = _catalog([350.])
    primaries = _catalog([52., 160., 525.])
    steps = {"left": (-44., 0.), "right": (44., 0.)}
    bad[70:180, 367:380] = True
    choice, scores = glow_recovery.choose_direction(hidden, primaries, bad, steps, extra_radius=0.)
    assert choice == "left"
    assert scores == {"left": {"cleared": 1, "retained": 2}, "right": {"cleared": 0, "retained": 3}}
    bad[:, :] = False
    bad[70:180, 321:334] = True
    assert glow_recovery.choose_direction(hidden, primaries, bad, steps, 0.)[0] == "right"
    assert glow_recovery.choose_direction([], primaries, bad, steps, 0.)[0] is None


def test_motion_gate_retains_only_recovered_candidates_supported_by_first_frame_mask_geometry():
    positions = [100., 230., 360., 490.]
    initial = _catalog(positions)
    moved = _catalog([*positions, 610.], (-44., 2.))
    bad = np.zeros((300, 760), dtype=bool)
    bad[75:176, 628:642] = True
    admitted, _, _ = glow_recovery.recover(initial, moved, bad, (-44., 2.), 2.5, _catalog([610.]), measure_width=False)
    rejected, _, _ = glow_recovery.recover(initial, moved, bad, (-44., 2.), 2.5, [], measure_width=False)
    assert admitted["accepted"] and rejected["accepted"]
    assert admitted["masked_hypotheses"] == [4] and rejected["masked_hypotheses"] == []
    assert [p["x"] for p in initial] == positions


def test_no_mask_does_not_spend_extra_observing_time():
    mask = np.zeros((300, 700), dtype=bool)
    image = np.zeros(mask.shape, dtype=np.float32)
    catalog = _catalog([120., 260., 400.])
    assert glow_recovery.censored_rims(image, mask, catalog) == ([], 0)


def test_partial_rim_geometry_ignores_the_obscured_side_even_with_large_invalid_values():
    shape = 190, 210
    profile = scenarios._pupil_psf(40., .31, 1.55, 4, .01, .31, .25, .57, (2.0, -.7))
    image, _ = scenarios.add_stars(shape, [(100.4, 95.2, 310_000., profile)])
    bad = np.zeros(shape, dtype=bool)
    bad[45:145, 117:130] = True
    image[bad] = 1e8
    fit = glow_recovery._partial_rim(image, bad.astype(np.float32), 10., 99., 96., 40.)
    np.testing.assert_allclose(fit[:3], [100.4, 95.2, 40.], atol=.5)
    assert 34 <= fit[3] < 64
