from fractions import Fraction
from itertools import product

import pytest

from ml.eval import coc_preserve_warnings as rules, coc_repeatability as repeat, coc_reviewed_sky as route
from ml.eval import coc_review_score as value


def test_veto_and_matched_cost_are_distinct():
    t = {budget: {k: .7 for k in rules.SOURCES} for budget in rules.BUDGETS}
    f = dict(scores={k: .3 for k in rules.SINGLES}, flagged=[])
    assert rules.accept(f, t, True) == []
    assert "screen" in rules.accept(f, t, False)
    f["scores"]["eligible_only"] = .75
    with pytest.raises(ValueError, match="disagrees"):
        rules.accept(f, t, False)
    f["flagged"] = ["eligible_only"]
    assert "screen" not in rules.accept(f, t, False)
    renamed = dict(seed=17, name="b", admit=["margin_repeat"])
    accepted = dict(seed=17, name="a", admit=["screen", "margin_repeat"])
    held = dict(seed=17, name="c", admit=[])
    rows = [renamed, accepted, held]
    scores = {(17, "b"): f, (17, "a"): dict(scores={k: .1 for k in rules.SINGLES})}
    rules.match_cost(rows, scores)
    assert all(a in accepted["admit"] and a not in renamed["admit"] for a in rules.MATCHED)
    assert not held["admit"]


def test_no_texture_can_cancel_an_earlier_warning():
    def model(n, bias):
        return dict(model=dict(coef=[bias]+[0]*n, center=[0]*n, scale=[1]*n))

    spec = dict(cuts={k: .7 for k in rules.SOURCES},
                fits=dict(rgb=model(3, 2), eligible_only=model(10, 0), persistence=model(13, -5)))
    v = dict(support=100, visible=90, blocked=10, cloud=30, different=4, uncertain=12,
             rgb_features=[.1, .2, .1])
    f = dict(appearance=[0]*6, persistence=[0]*4, status="paired")
    assert route.decision(v, f, "paired", spec)["estimate"] == pytest.approx(1/3)
    decision = route.decision(v, f, "paired", spec, preserve_warnings=True)
    assert decision["estimate"] is None
    assert decision["screen"]["warnings"]["rgb"]["review"]
    assert decision["abstain"] == ["obstruction_review"]
    del spec["fits"]["eligible_only"]
    closed = route.decision(v, f, "paired", spec, preserve_warnings=True)
    assert closed["estimate"] is None and closed["abstain"] == ["unavailable_review_model"]


def test_repeatability_uses_only_accepted_predictions():
    def model(seed, pred, keep):
        return dict(seed=seed, name="one", group="test", history="paired",
                    camera=[5, pred, 20], admit=["screen"] if keep else [])

    records = [model(17, 10, True), model(18, 12, True), model(19, 20, False)]
    assert repeat.combine(records, 2, 10) == Fraction(11, 20)
    assert repeat.combine(records, 3, 100) is None
    records[-1]["admit"] = ["screen"]
    assert repeat.combine(records, 2, 25) is None
    assert repeat.combine(records, 3, 100) == Fraction(3, 5)
    for key, v in (("group", "other"), ("name", "two"), ("seed", 18), ("history", "off")):
        with pytest.raises(ValueError):
            repeat.combine([*records[:2], dict(records[2], **{key: v})], 1, 100)


def test_exact_bad_status_vs_all_small_label_completions():
    for n in range(1, 8):
        for sky, cloud, blocked in product(range(n+1), repeat=3):
            if sky+cloud+blocked > n:
                continue
            for q in (Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(7, 13), Fraction(1)):
                outcomes = set()
                for d in range(sky+cloud, n-blocked+1):
                    for c in range(cloud, d-sky+1):
                        outcomes.add(10*(n-d) > 3*n or abs(Fraction(c, d)-q) > Fraction(1, 4))
                expected = "unknown" if len(outcomes) > 1 else ("bad" if True in outcomes else "good")
                assert repeat.truth_bounds([sky, cloud, blocked], n, q) == expected


def test_changed_camera_support_and_fixed_sample():
    rows = [dict(name="a", counts=[2, 1, 0], support=6, group="night", seed=17, camera=[0, 1, 2]),
            dict(name="b", counts=[3, 0, 0], support=7, group="night", seed=17, camera=[1, 1, 2])]
    summary = value.bounds.interval_summary(rows)
    item = dict(id="one", open=3, held=0)
    expected = value.target(rows, summary, {"a": item})
    assert value.update(expected, {"other": [0, 0, 1]}) == summary["free"]
    fully = value.update(expected, {"one": [0, 3, 0]})
    assert fully[0] == pytest.approx(fully[1])
    with pytest.raises(ValueError, match="support"):
        value.target(rows, summary, {"a": dict(item, open=2)})
