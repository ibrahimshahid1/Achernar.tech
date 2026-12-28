import numpy as np
import pytest

from ml.eval.bge import glow_motion, glow_pairs


def _catalog(xs, shift=(0., 0.), growth=0.):
    return [dict(x=x + shift[0], y=120. + shift[1], r=40. + growth, hfr_px=29. + .72 * growth) for x in xs]


def test_bounded_pointing_refit_recovers_a_severe_strip_target():
    visible = [100., 245., 390.]
    first = _catalog(visible)
    second = _catalog([*visible, 530.], (-44., 4.), growth=4.)
    bad = np.zeros((280, 740), dtype=bool)
    bad[65:170, 546:559] = True
    prior = (-40.4, 4.)
    assert not glow_pairs.confirm(first, second, bad, prior, measure_width=True)["accepted"]
    refined, report = glow_motion.refine_translation(first, second, prior, 4.5)
    assert refined == pytest.approx((-44., 4.))
    assert report == {"reason": "refined", "votes": 3}
    result = glow_pairs.confirm(first, second, bad, refined, measure_width=True)
    assert result["accepted"] and result["masked_hypotheses"] == [3]
    assert result["second_unmatched"] == 1 and result["added_exposures"] == 1


def test_refit_keeps_static_shells_and_unrealistically_uncertain_motion_unconfirmed():
    points = [100., 245., 390.]
    first = _catalog(points)
    static = _catalog(points, growth=4.)
    estimated = (-42., 4.)
    old, result = glow_motion.refine_translation(first, static, estimated, 4.5)
    assert old == estimated and result["reason"] == "insufficient_matches"
    shifted = _catalog(points, (-46., 4.), growth=4.)
    assert glow_motion.refine_translation(first, shifted, estimated, 2.)[0] == estimated
    with pytest.raises(ValueError, match="bounded"):
        glow_motion.refine_translation(first, static, estimated, 42.)


def test_refit_rejects_incoherent_offsets_within_the_pointing_prior():
    first = _catalog([100., 220., 340., 460.])
    moved = _catalog([100., 220., 340., 460.], (-43., 0.))
    for item, adjustment in zip(moved, (-2., -1., 1., 2.5), strict=True):
        item["x"] += adjustment
    guess = (-43., 0.)
    result, report = glow_motion.refine_translation(first, moved, guess, 4.5)
    assert result == guess and report["reason"] == "incoherent_motion"
