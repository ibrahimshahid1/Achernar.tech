from fractions import Fraction

import numpy as np
import pytest

from ml.eval import coc_selective_risk as risk


def member(cloud):
    return dict(visible=10, low=dict(bounded=5, temperature=2),
                cloud=dict(bounded=cloud, temperature=cloud))


def test_strict_majority_and_opposing_seed():
    predicted, scores = risk.reliability([member(i) for i in (9, 5, 4)])
    assert not predicted
    assert scores == dict(raw=Fraction(-1, 2), temperature=Fraction(-1, 5),
                          distance=0, worst_seed=Fraction(-2, 5))
    for bad in (dict(member(3), visible=0), member(11), dict(member(2), cloud=dict(bounded=2, temperature=3))):
        with pytest.raises(ValueError):
            risk.reliability([bad, member(1), member(3)])


def fixture():
    return [dict(date=i//4, label=False, prediction=i%2 == 0,
                 scores=dict.fromkeys(risk.RULES, (i%4)//2), tie=bytes([i])) for i in range(16)]


def test_equal_coverage_stable_under_label_changes_and_permutation():
    rows = fixture()
    choices = risk.keep(rows, "distance", 50, True)
    assert np.flatnonzero(choices).tolist() == [2, 3, 6, 7, 10, 11, 14, 15]
    for row in rows:
        row["label"] = not row["label"]
    assert np.array_equal(choices, risk.keep(rows[::-1], "distance", 50, True)[::-1])


def test_forward_cutoffs_use_only_earlier_scores():
    rows = fixture()
    check = risk.forward(rows)
    change = risk.forward([dict(r, scores=dict.fromkeys(risk.RULES, 10)) if r["date"] > 1 else r
                           for r in rows])
    for k in risk.RULES:
        assert check["by_method"][k]["clear"]["retained"] == 2
        assert change["by_method"][k]["clear"]["retained"] == 4
        for key in ("cutoff", "tie"):
            assert change["by_method"][k]["clear"][key] == check["by_method"][k]["clear"][key]


def test_bootstrap_resamples_intact_dates():
    vals = np.array([1, 0, 0, 1], dtype=bool)
    mask = np.ones(4, dtype=bool)
    out = risk.paired_by_date((vals, mask, ~vals, mask), [1, 1, 2, 2], 100)
    assert out["dates"] == 2 and out["percentile95_pp"] == [0., 0.]


def test_shared_predictions_cancel_in_identification_range():
    a = dict(truth=dict(good=5, bad=1, unknown=2))
    b = dict(truth=dict(good=3, bad=2, unknown=3))
    assert risk.risk_difference(a, b) == [-4, 1]
    assert risk.risk_difference(b, a) == [-1, 4]
    assert risk.risk_difference(dict(truth={}), dict(truth={})) == [0, 0]
