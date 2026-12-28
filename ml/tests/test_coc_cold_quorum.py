"""Exercise joint release decisions with small, enumerable camera truths."""

from fractions import Fraction
from itertools import product

import pytest

from ml.eval import coc_cold_quorum as q


def calls(registered=(1, 2, 3), cold=(1, 2, 3), counts=(2, 2, 0), gate="ambiguous"):
    def outcome(n):
        return {
            "estimate_counts": None if n is None else [n, 8],
            "abstain": ["low_margin"] if n is None else [],
        }

    return [
        {
            "seed": i,
            "episode": "night",
            "name": "exposure",
            "fold": 1,
            "counts": counts,
            "support": 8,
            "gate": gate,
            "original_history": "paired",
            "current": {"current_cloud": b or 0, "visible": 8},
            "outcomes": {"registered": outcome(a), "cold_existing": outcome(b)},
        }
        for i, (a, b) in enumerate(zip(registered, cold, strict=True), 17)
    ]


def test_refusals_are_never_estimates():
    r = q.image(calls(cold=(None, 0, 5)))
    cold = r["modes"]["cold_existing"]
    assert cold["support"] == 2
    assert cold["reasons"] == {"low_margin": 1}
    assert cold["predictions"][q.LOOSE]["ratio"] == [5, 16]
    assert q.PRIMARY not in cold["predictions"]
    assert "q2_span10" not in cold["predictions"]
    assert q.summarize([r])["withdrawn"] == 1
    assert q.summarize([r])["modes"]["cold_existing"]["lost_to_unanimity"]["issued"] == 1


@pytest.mark.parametrize("p,other", [(1, 1), (2, 7), (3, 5), (2, 4), (7, 8)])
def test_truth_is_shared_across_estimates(p, other):
    r = q.image(calls((p,) * 3, (other,) * 3))
    delta = set()
    for missing in product(range(3), repeat=4):
        d = 8 - missing.count(2)
        truth = Fraction(2 + missing.count(1), d)

        def bad(n, visible=d, cloud=truth):
            return 10 * (8 - visible) > 24 or abs(cloud - Fraction(n, 8)) > Fraction(1, 4)

        delta.add(bad(other) - bad(p))
    assert r["cold_minus_registered_bad"] == [min(delta), max(delta)]
    assert q.summarize([r])["good_change"] == [-max(delta), -min(delta)]


def test_high_obstruction_and_new_cold_report():
    r = q.image(calls((None, 1, 2), (0, 1, 2), (2, 2, 4), "high"))
    assert r["cold_minus_registered_bad"] == [1, 1]
    summary = q.summarize([r])
    assert summary["added"] == 1
    assert summary["modes"]["cold_existing"]["policies"][q.PRIMARY]["definite_high"] == 1
    assert summary["good_change"] == [0, 0]


def test_missing_geometry_and_mismatched_calls():
    empty = calls((None,) * 3, (None,) * 3, None, "missing")
    for r in empty:
        r.update(support=None, current=None)
    assert q.image(empty)["cold_minus_registered_bad"] == [0, 0]
    for kind, value in (("episode", "other"), ("counts", (0, 4, 3)), ("seed", 19), ("current", None)):
        rows = calls()
        rows[0][kind] = value
        with pytest.raises(ValueError):
            q.image(rows)
    rows = calls()
    rows[1]["outcomes"]["cold_existing"]["abstain"] = ["low_margin"]
    with pytest.raises(ValueError):
        q.image(rows)
