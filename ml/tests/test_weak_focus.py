"""Weak-field brightness and paired-design controls."""

from dataclasses import replace

import numpy as np
import pytest

from ml.eval.bge import recovery_sweeps as sweeps, weak_focus as study


def test_no_prior_means_amplitude_scales_each_exposure_independently():
    rng = np.random.default_rng(1)
    grid = rng.uniform(-1, 3, size=(4, 3, 5, 8))
    weights = np.asarray([1.0, 0.3, 0.8, 4.0])
    base, curve = study.independent_flux(grid)
    scaled, adjusted = study.independent_flux(grid * weights[:, None, None, None])
    np.testing.assert_allclose(scaled, base * weights[:, None, None])
    np.testing.assert_allclose(adjusted, curve * weights[:, None] ** 2)
    np.testing.assert_array_equal(
        study.independent_flux(-np.ones_like(grid))[1], np.zeros_like(curve)
    )
    with pytest.raises(ValueError, match="five"):
        study.independent_flux(grid[:, :, :4])


def test_identical_tracks_match_registered_control_and_keep_masks():
    render = sweeps.renderer("variable_right")
    frames = [
        render(study.FIELD, 1726472101, "coarse", p, i)
        for p in study.classic.grid(9979, 17, 50)
        for i in range(3)
    ]
    expected = study.width.measure_stage(
        [f.image for f in frames], [f.masks for f in frames], registered=True
    )
    count, result = study.estimates(frames)
    assert count == len(expected["tracks"]) >= 2
    assert result["measured"] == expected["frames"]
    masked = replace(
        frames[0], masks={"bad": np.ones_like(frames[0].image, dtype=bool)}
    )
    count, blocked = study.estimates([masked, *frames[1:]])
    assert count == 0
    assert all(x["hfr"] is None for v in blocked.values() for x in v)


def design(seeds):
    return [
        dict(
            seed=s,
            setting=name,
            offset=d + study.PHASES[i % len(study.PHASES)],
            measured=dict(error=30),
            free=dict(error=0),
        )
        for i, s in enumerate(seeds)
        for name in sweeps.MIXED
        for d in study.scenes.START_OFFSETS
    ]


def test_gates_check_each_direction_even_when_overall_correct_improves():
    seeds = (1, 2, 3)
    rows = design(seeds)
    assert study.assess(rows, seeds)["passed"]
    for row in rows:
        if row["setting"] == "variable_left":
            row["measured"]["error"] = None
    left = next(r for r in rows if r["setting"] == "variable_left")
    left["free"]["error"] = 27
    result = study.assess(rows, seeds)
    assert result["checks"]["positive_lower_bound"]
    assert not result["checks"]["no_extra_wrong"] and not result["passed"]
    with pytest.raises(ValueError, match="duplicated"):
        study.assess([*rows[1:], rows[1]], seeds)


def test_tolerances_and_decline_counts():
    rows = [
        dict(measured=dict(error=e), free=dict(error=e))
        for e in (None, 13, 25, -25, -26, -12)
    ]
    assert study.scores(rows)["free"] == dict(correct=4, tight=1, wrong=1, declined=1)
