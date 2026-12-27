"""Separate obstruction and conditional visible-sky error tests."""

from copy import deepcopy

import numpy as np
import pytest

from ml.eval import coc_conditional as study
from ml.eval import coc_risk_inputs as inputs


def rows(prefix):
    out = []
    for i in range(50):
        x = dict.fromkeys(inputs.NAMES, 0.0)
        x.update(visible_uncertainty=(i % 7) / 10, brightness=i / 50, blocked_fraction=i % 11 / 100.0)
        view = dict(support=100, blocked=i % 11, cloud=0, features=x)
        counts = [0] * 9
        # Alternating class outcomes include undefined predictions on a clear label.
        counts[[0, 3, 6, 2, 0][i % 5]] = 20
        out.append(
            dict(
                name=prefix + str(i),
                group=prefix + str(i // 5),
                mask="demo",
                camera=view,
                counts={inputs.REFERENCES[-1]: counts},
            )
        )
    return out


def test_conditional_fit_uses_high_and_undefined_cases_correctly():
    a = rows("train")
    model, x = study.estimate(a)
    assert (model["n"], model["open_known"], model["high"], model["severe_open"]) == (50, 30, 10, 10)
    y = study.predict(x, x, model, model["block"])
    p = study.risk.scores(x, model["block"])["screen"]
    q = study.risk.scores(x, model["conditional"])["screen"]
    np.testing.assert_allclose(y["screen"], 1 - (1 - p) * (1 - q))
    assert (y["screen"] >= p).all() and max(y["screen"]) <= 1
    assert 0 <= min(y["max_percentile"]) <= max(y["max_percentile"]) <= 1


def test_new_decisions_do_not_read_test_targets():
    a, b = rows("train"), rows("test")
    alternate = deepcopy(b)
    for r in alternate:
        r["counts"][inputs.REFERENCES[-1]] = [0] * 8 + [42]
    _, first, info = study.apply(a, b, 17, 0)
    _, second, changed = study.apply(a, alternate, 17, 0)
    assert info == changed
    assert first[0]["risk"] != second[0]["risk"]
    for left, r in zip(first, second, strict=True):
        assert left["keep"] == r["keep"] and left["scores"] == r["scores"]
    for arm in study.CONTROLS:
        assert sum(arm + "_matched" in r["keep"] for r in first) == sum("screen" in r["keep"] for r in first)
    with pytest.raises(ValueError, match="Overlapping"):
        study.apply(a, a, 17, 0)


def test_primary_result_changes_abort_analysis():
    original, _, _ = study.apply(rows("train"), rows("test"), 17, 0)
    before = original[2]
    other = deepcopy(before)
    study.check(before, other)
    other["scores"]["screen"] += 0.001
    with pytest.raises(ValueError, match="score"):
        study.check(before, other)
    with pytest.raises(ValueError, match="report"):
        study.check(before, dict(before, group="changed"))
