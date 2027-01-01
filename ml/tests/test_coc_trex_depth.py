"""Controls for the TREx depth, reference and clock experiments."""
import numpy as np
import pytest

from ml.eval import coc_trex_clock as clock
from ml.eval import coc_trex_depth as depth
from ml.eval import coc_trex_reference as ref


@pytest.mark.parametrize("n", depth.DEPTHS)
def test_exposures_partition_an_entire_parity(n):
    groups = depth.exposure_groups(10, n)
    assert groups.shape == (10 // n, n)
    assert sorted(groups.flatten()) == list(range(10))
    assert (np.diff(groups, axis=1) == 10//n).all()


def test_incomplete_depth_fails():
    with pytest.raises(ValueError):
        depth.exposure_groups(10, 3)


def test_empty_contrast_and_reference_subtraction():
    x = np.zeros((48, 48), dtype=np.uint16)
    x[21, 18] = 2000
    core = np.ones_like(x, dtype=bool)
    fields = ref.make_fields(x, x, x, core)
    assert set(fields) == set(ref.METHODS)
    assert not fields["ten_frame_reference"].any()
    assert not fields["one_frame_reference"].any()
    assert fields["spatial_band"].max() > 0
    assert np.isfinite(fields["spatial_whitened"]).all()
    assert not ref.spatial_whiten(np.zeros_like(x, dtype=float), core).any()
    # Unsigned sensor samples must be promoted before taking differences.
    negative = ref.make_fields(np.zeros_like(x), x, x, core)
    assert np.allclose(negative["one_frame_reference"], -fields["spatial_band"])


def test_time_grid_drops_nonpositive_lags_and_keeps_shared_offsets():
    assert clock.candidates(60) == [60, 120, 240, 420]
    assert set(clock.candidates(1200)) & set(clock.candidates(1560)) == {1200, 1380, 1560}


def test_ambiguous_and_spurious_maxima():
    scores = {1: .7, 2: .7 + 1e-13, 3: .25}
    assert clock.rank_lags([1, 2, 3], scores, {}, 0)["winner_s"] is None
    assert clock.rank_lags([], {}, {}, 0)["winner_s"] is None
    # The winner of a lag search can still lose to either negative control.
    for stationary, shift in ((.8, .1), (.4, .8)):
        r = clock.rank_lags([3, 1], scores, {1: shift}, stationary)
        assert r["winner_s"] == 1
        assert r["margin_control_r"] == pytest.approx(-.1)
        assert r["margin_runner_up_r"] == pytest.approx(.45)
