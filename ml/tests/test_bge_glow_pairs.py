import numpy as np
import pytest

from ml.eval.bge import glow_pairs


def catalog(xs, *, shift=0, growth=0):
    return [dict(x=x + shift, y=130., r=30. + growth, hfr_px=22. + .75 * growth) for x in xs]


def test_matching_motion_and_width_can_restore_an_earlier_masked_hypothesis():
    mask = np.zeros((300, 680), dtype=bool)
    mask[110:150, 560:565] = True
    original = catalog([120, 260, 400])
    second = catalog([120, 260, 400, 540], shift=-45, growth=4)
    result = glow_pairs.confirm(original, second, mask, (-45., 0.), measure_width=True)
    assert result["accepted"]
    assert result["width_shift_px"] == pytest.approx(3.0)
    assert result["votes"] == [(0, 0), (1, 1), (2, 2)]
    assert result["masked_hypotheses"] == [3]
    assert result["first_unmatched"] == 0
    assert result["second_unmatched"] == 1
    assert result["exposures"] == 2 and result["added_exposures"] == 1


def test_static_detector_centers_fail_motion_even_when_shell_width_changes():
    mask = np.zeros((300, 680), dtype=bool)
    original = catalog([120, 260, 400, 540])
    false_shells = catalog([120, 260, 400, 540], growth=4)
    assert glow_pairs.confirm(original, false_shells, mask, (0., 0.), measure_width=True)["accepted"]
    corrected = glow_pairs.confirm(original, false_shells, mask, (-45., 0.), measure_width=True)
    assert not corrected["accepted"]
    assert not corrected["votes"] and not corrected["masked_hypotheses"]


def test_pointing_only_checks_width_stability_and_rejects_a_stationary_blank():
    mask = np.zeros((300, 680), dtype=bool)
    original = catalog([120, 260, 400, 540])
    moved = catalog([120, 260, 400, 540], shift=-45)
    assert glow_pairs.confirm(original, moved, mask, (-45., 0.), measure_width=False)["accepted"]
    assert not glow_pairs.confirm([], [], mask, (-45., 0.), measure_width=False)["accepted"]
