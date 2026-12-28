from itertools import product

import numpy as np

from ml.eval.bge import companion_repeat_study as repeat
from ml.eval.bge import scenarios as sc


def track(x, change):
    return {"xy": [(x, 15.0), (x + 4.0, 12.0)], "shifts": dict.fromkeys(repeat.ARMS, change)}


def test_repeat_links_require_agreement_at_both_measured_endpoints():
    first = [track(10.0, 0.21), track(20.0, 0.21)]
    original = track(10.1, 0.2)
    moved_second = dict(track(20.1, 0.2), xy=[(20.1, 15.0), (26.0, 12.0)])
    assert repeat.links(first, [original, moved_second]) == {0: 0}
    assert repeat.links(first, [original, original]) == {}


def test_first_and_three_decisions_share_measured_roster_and_field_rule():
    first = [track(x, 0.26) for x in (10.0, 30.0, 50.0, 70.0)]
    second = [track(x + 0.05, 0.15) for x in (10.0, 30.0, 50.0)]
    third = [track(x - 0.12, 0.13) for x in (10.0, 30.0, 50.0)]
    native, matched, arms = repeat.decisions((first, second, third))
    assert len(native) == 4 and len(matched) == 3
    for arm in arms.values():
        assert arm["first_native"][0] == arm["first_matched"][0] == "growth"
        assert arm["three_pairs"][0] == "hold"
        np.testing.assert_allclose(arm["three_pairs"][1], 0.18)


def test_single_pair_can_move_when_common_roster_has_inadequate_tracks():
    first = [track(x, 0.26) for x in (10.0, 30.0, 50.0)]
    later = [track(x + 0.05, 0.15) for x in (10.0, 30.0)]
    native, matched, arms = repeat.decisions((first, later, later))
    assert len(native) == 3 and len(matched) == 2
    for arm in arms.values():
        assert arm["first_native"][0] == "growth"
        assert arm["first_matched"][0] == arm["three_pairs"][0] == "blocked_insufficient"


def test_noise_and_repeatable_error_decomposition():
    result = repeat.decomposition([[1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]])
    assert result["within_variance_px2"] == 0.0
    assert result["repeatable_mse_px2"] == result["pooled_one_pair_mse_px2"] == 1.0
    assert result["signed_mean_bias_px"] == 0.0
    result = repeat.decomposition([[1.0, 2.0, 3.0]])
    assert result["within_variance_px2"] == 1.0
    np.testing.assert_allclose(
        result["within_variance_px2"] + result["repeatable_mse_px2"], result["pooled_one_pair_mse_px2"]
    )


def test_repeat_noise_is_reproducible_and_distinct_between_epochs_and_draws():
    psf = {"model": "gaussian", "sigma_px": 1.1}
    source = (15.0, 10.0, 9000.0, psf)
    extra = (17.0, 12.0, 1000.0, psf)
    sky = np.full((24, 32), 1100.0)
    frames = tuple(
        sc._v2_frame("dev", "test", 1, 0, sc.SPLIT_DEV, "test", stars, {}, 32, 24, sky=sky)
        for stars in ([source, extra], [source])
    )
    exposures = [
        repeat.exposure_pair_views(frames, 345, draw, epoch) for draw, epoch in product(range(3), range(2))
    ]
    assert len({views[1].input_hashes()["image"] for views in exposures}) == 6
    rerun = repeat.exposure_pair_views(frames, 345, 0, 0)
    assert rerun[0].input_hashes() == exposures[0][0].input_hashes()
    np.testing.assert_allclose(rerun[0].image[0], rerun[1].image[0])
    assert abs(float(rerun[0].image.sum() - rerun[1].image.sum()) - 1000) < 100
