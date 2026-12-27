"""Registration, coverage, abstention and pairing checks on generated tensors."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from ml.eval import coc_fraction as frac, coc_motion as motion


def scene():
    rng = torch.Generator().manual_seed(58)
    return .15+.6*torch.rand((3, 128, 128), generator=rng)


def test_registration_restores_global_shifts_and_preserves_a_centrally_tapered_change():
    x = scene()
    for k, prior in motion.scenarios(x[None]):
        restored, decision = motion.register(x, prior[0])
        dx, dy = motion.SHIFTS[k]
        assert (decision["dx"], decision["dy"]) == (-dx, -dy)
        assert decision["supported"]
        if k == "interior":
            assert torch.equal(restored, prior[0]) and not torch.equal(x, prior[0])
        else:
            assert torch.equal(restored[:, 2:-2, 2:-2], x[:, 2:-2, 2:-2])


def test_contrast_change_one_quadrant_or_flat_images_and_moved_copies():
    x = scene()
    d = motion.estimate(x, .8*motion.translate(x, 2, 2)+.05)
    assert d["supported"] and d["dx"] == d["dy"] == -2
    one = torch.full_like(x, .2)
    assert not motion.estimate(one, one)["supported"]
    one[:, :48, :48] = x[:, :48, :48]
    shifted = motion.translate(one, -2, 1)
    result, d = motion.register(one, shifted)
    assert not d["supported"] and torch.equal(result, shifted)
    copy = motion.duplicate_test(x)
    assert copy["moved"] is None
    assert copy["original"] == copy["restored"] == "near_duplicate"
    with pytest.raises(ValueError):
        motion.estimate(x.double(), x)
    with pytest.raises(ValueError):
        motion.translate(x, 4, 1)


def test_no_change_to_predictions_when_no_correction_applied():
    x = scene()
    row = dict(name="x", offsets={k: motion.estimate(x, x) for k in motion.SHIFTS},
               duplicate=motion.duplicate_test(x), counts={k: [1] for k in motion.NAMES})
    trial = motion.diagnostics(None, [[row]], {"x": {"seconds": 300}})
    assert trial["registration"]["horizontal"]["uncorrected"] == 1
    row["counts"][motion.ALIGNED["clean"]] = [2]
    with pytest.raises(ValueError, match="Stationary"):
        motion.diagnostics(None, [[row]], {"x": {"seconds": 300}})


def test_strict_cutoff_shared_obstruction_and_undefined_sky():
    # 30% blocked is still eligible. Two methods predict 0.3 and 0.6
    # of the ROI as cloud, but the cloud share divides by 0.7.
    now = [3, 0, 0, 1, 3, 0, 0, 0, 3]
    prior = [1, 2, 0, 0, 4, 0, 0, 0, 3]
    high = [3, 0, 0, 1, 2, 1, 0, 0, 3]
    opaque = [0]*8+[10]
    missing = [0]*6+[7, 3, 0]
    x = np.asarray([[[now, prior], [high, high], [opaque, opaque], [missing, missing]]])
    errors, blocked, high_truth, visible = frac.fractions(x)
    assert errors[0, 0].tolist() == pytest.approx([-100/7, 200/7])
    assert blocked.tolist() == [[False, True, True, False]]
    assert high_truth.tolist() == [False, False, True, True]
    assert visible.tolist() == [7, 7, 0, 0]
    out = frac.report(x, ["a", "b", "c", "c"], [frac.CURRENT, frac.TEMPORAL])
    assert out["obstruction_table"] == [[1, 1], [1, 1]]
    assert out["diagnostic"]["cases"] == 1 and out["all_defined"]["cases"] == 2
    assert out["diagnostic"]["arms"][frac.TEMPORAL]["paired_95"] is None
    assert out["diagnostic"]["arms"][frac.TEMPORAL]["new"] == 1
    x[0, 0, 1] = high
    with pytest.raises(ValueError, match="obstruction"):
        frac.fractions(x)
    x[0, 0, 1, 0] += 2
    with pytest.raises(ValueError, match="Annotation"):
        frac.fractions(x)


def test_episode_mean_preserves_seed_balance_and_zero_support():
    # A is weighted once even with more frames. The first seed sees an
    # error of 6 on A and the second seed sees 2. B contributes 20.
    e = np.zeros((2, 4, 2))
    e[:, :, 1] = [[3., 6., 9., 20.], [2., 99., 99., 20.]]
    eligible = np.array([[1, 1, 1, 1], [1, 0, 0, 1]], bool)
    args = (["a", "a", "a", "b"], [frac.CURRENT, frac.TEMPORAL])
    result = frac.compare(e, eligible, *args)
    assert result["cases"] == 6 and result["episodes"] == 2
    z = result["arms"][frac.TEMPORAL]
    assert z["mean_abs"] == z["change"] == 12.
    assert z["by_seed"] == [13., 11.] and z["paired_95"] == [4., 20.]
    assert frac.compare(e, np.zeros_like(eligible), *args)["arms"] == {}
