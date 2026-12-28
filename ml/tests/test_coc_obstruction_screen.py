import numpy as np
import pytest

from ml.eval import coc_obstruction_screen as obs, coc_risk_inputs as inputs


def rows(prefix):
    cases = ["high", "low", "low", "ambiguous"] * 10
    return [dict(name=f"{prefix}-{i}", group=prefix, x=np.array([.1+i*.01, .3, .0]), gate=t)
            for i, t in enumerate(cases)]


def test_no_temporal_features():
    f = {k: .2 for k in inputs.NAMES}
    c = dict(support=100, blocked=20, cloud=16, features=f)
    v = obs.as_features(c)
    assert np.allclose(v, [.2]*3)
    c["features"]["change"] = 1
    c["features"]["temporal_blocked"] = .85
    assert np.array_equal(obs.as_features(c), v)
    c["features"]["blocked_fraction"] = .1
    with pytest.raises(ValueError):
        obs.as_features(c)


def test_episode_overlap_and_unseen_targets():
    train, test = rows("fit"), rows("novel")
    with pytest.raises(ValueError):
        obs.evaluate(train, train, 17, 1)
    first, fit = obs.evaluate(train, test, 17, 1)
    for r in test:
        r["gate"] = "ambiguous"
    second, other = obs.evaluate(train, test, 17, 1)
    assert fit == other and [r["flagged"] for r in first] == [r["flagged"] for r in second]
    assert fit["train"] == {"high": 10, "low": 20, "ambiguous": 10}


def test_matched_counts_and_rejections():
    test = rows("out")
    test[0].update(x=None, gate="missing")
    result, _ = obs.evaluate(rows("in"), test, 17, 1)
    arms = obs.summary(result, "matched")
    assert len({arms[k]["reports"] for k in obs.ARMS[1:]}) == 1
    assert all(a["groups"]["missing"]["flagged"] == 1 for a in arms.values())
    assert arms["hard"]["reports"] == len(test)-1
    assert obs.evidence(result)["low"]["episodes"] == 1
