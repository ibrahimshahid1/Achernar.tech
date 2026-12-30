"""The track join holds one axis fixed in each contrast and requires exact history."""
import pytest

from ml.eval import coc_trex_tracked_response as response


def test_contrasts_hold_the_other_axis_fixed():
    near = dict(scores={"clock": .2, "swapped": .6, "noage": .3})
    far = dict(scores={"clock": .7, "swapped": .3, "noage": .4})
    clock = response.compare([near, far], "clock", "swapped")
    assert clock == pytest.approx(dict(
        age_change_on_336_pixels=40, age_change_on_1200_pixels=40,
        pixel_change_at_336_age=10, pixel_change_at_1200_age=10, real_1200_minus_real_336=50,
    ))
    noage = response.compare([near, far], "noage", "noage")
    assert noage == pytest.approx(dict(
        age_change_on_336_pixels=0, age_change_on_1200_pixels=0,
        pixel_change_at_336_age=10, pixel_change_at_1200_age=10, real_1200_minus_real_336=10,
    ))


def test_exact_track_rejects_changed_age_or_predecessor():
    checks = {key: dict(exact=dict(supported=False)) for key in response.CONTROLS}
    checks["sidereal"] = dict(exact=dict(supported=True))
    track = dict(id="target", anchors=["target", "near", "far", f"{response.CAMERA}-extra"],
                 ages_s=[0, 336.25, 1199.5, 1020], fixed_rim_both=True,
                 other_frozen_checks_clear_both=True, measurements=checks)
    shared = dict(
        camera=response.CAMERA, id="target", scores=dict(current=.1),
        fallback={"3": dict(diagnostic_route="retrospective_probe_only", cloud_fraction=.1)},
        equal_age_logit_checks={seed: 4 for seed in response.SEEDS},
    )
    near = dict(shared, age=336.25, previous_id="near")
    far = dict(shared, age=1199.5, previous_id="far")
    ages = [3, 336, 1200]
    response.matched_track(track, [near, far], ages)
    with pytest.raises(ValueError, match="disagree"):
        response.matched_track(track, [near, dict(far, age=1199.51)], ages)
    with pytest.raises(ValueError, match="disagree"):
        response.matched_track(track, [near, dict(far, previous_id="substituted")], ages)
    with pytest.raises(ValueError, match="crossed real ages"):
        response.matched_track(track, [near, dict(far, equal_age_logit_checks={})], ages)
    checks["stationary"]["exact"]["supported"] = True
    with pytest.raises(ValueError, match="negative control"):
        response.matched_track(track, [near, far], ages)
