"""Synthetic fixtures only. No sealed validation or swarm data required."""

import numpy as np
import pytest

from ml.eval import coc_obstruction_order as order
from ml.eval import coc_obstruction_order_study as study
from ml.train import coc_folds as folds


def fixture():
    # a is at least 40% blocked. b and c are below 30%. d is 20–39%.
    fractions = (
        ("a", "night1", 40, 80),
        ("b", "night2", 0, 10),
        ("c", "night2", 10, 20),
        ("d", "night3", 20, 39),
        ("e", "night1", 0, 10),
    )
    rows, truth = [], {}
    for k, group, lo, hi in fractions:
        a = order.area.bounds([100 - hi, 0, lo], 100)
        rows.append({"name": k, "group": group, "gate": a["gate"]})
        truth[k] = a
    return rows, truth


def test_strict_disjoint_intervals_same_group_excluded_and_episode_weighted():
    rows, truth = fixture()
    i, j, w = order.pairs(rows, truth, certain_only=False)
    edges = {(rows[a]["name"], rows[b]["name"]): weight for a, b, weight in zip(i, j, w, strict=True)}
    assert edges == {("a", "b"): 0.5, ("a", "c"): 0.5, ("a", "d"): 0.5, ("d", "e"): 0.5, ("d", "b"): 1.0}
    # Touching intervals are incomparable, including 20/100 == 2/10.
    truth["c"] = order.area.bounds([8, 0, 1], 10)
    ii, jj, ww = order.pairs(rows, truth, certain_only=False)
    assert all(np.array_equal(x, y) for x, y in zip((i, j, w), (ii, jj, ww), strict=True))
    i, j, w = order.pairs(rows, truth, certain_only=True)
    assert list(zip(i, j, w, strict=True)) == [(0, 1, 0.5), (0, 2, 0.5)]
    rows[-1]["gate"] = "ambiguous"
    with pytest.raises(ValueError, match="proof"):
        order.pairs(rows, truth, certain_only=False)


def test_rank_sign_weight_replication_and_zero_variance():
    x = np.array([[2.0, 1.0], [0.0, 1.0], [3.0, 1.0]])
    m = order.fit(x, ([0, 2], [1, 1], [1.0, 2.0]))
    m2 = order.fit(x, ([0, 2, 2], [1, 1, 1], [1.0, 1.0, 1.0]))
    assert np.allclose(m["coef"], m2["coef"])
    assert m["coef"][0] > 0 and m["coef"][1] == 0 and m["gradient"] < 1.0e-8
    assert m["loss"] < np.log(2.0)
    for pairs in [([], [], []), ([0], [1], [0]), ([1], [1], [1]), ([-1], [0], [1])]:
        with pytest.raises(ValueError):
            order.fit(x, pairs)


def test_strict_train_cutoff_and_ties():
    model = {"coef": [1.0], "center": [0.0], "scale": [1.0]}
    spec = {"model": model, "training": [0.0] * 9 + [1.0]}
    percentile, flags = order.calibrate(np.array([[0.0], [0.1], [2.0]]), spec, [10, 20])
    assert percentile.tolist() == [0.0, 0.9, 1.0]
    assert flags[10].tolist() == flags[20].tolist() == [False, True, True]


def test_untrusted_history_returns_same_scores_and_decisions_as_single_frame():
    rows = [{"name": "now", "x": np.array([0.1, 0.2, 0.05])}]
    features = {"now": {"appearance": [1.0] * 6, "persistence": None, "status": "core_misaligned"}}
    current = {"model": {"center": [0.0] * 9, "coef": [1.0] * 9, "scale": [1.0] * 9}, "training": [1.0] * 20}
    specs = {k: current if k == "appearance" else {"deliberately": "invalid"} for k in order.ROUTES}
    a = order.evaluate(rows, features, specs, study.BUDGETS)
    assert all(
        rank.tolist() == [1.0] and all(x.tolist() == [True] for x in flags.values())
        for rank, flags in a.values()
    )
    features["now"]["persistence"] = [1.0] * 4
    with pytest.raises(ValueError, match="history"):
        order.evaluate(rows, features, specs, study.BUDGETS)


def test_missing_paired_comparisons_reuse_current_model():
    rows, truth = fixture()
    data, features = [], {}
    for i in range(25):
        r = rows[i % len(rows)]
        name = str(i)
        data.append(dict(r, name=name, x=np.array([0.2, 0.25, i / 100])))
        truth[name] = truth[r["name"]]
        features[name] = {"appearance": [1.0] * 6, "persistence": None, "status": "missing"}
    specs = order.models(data, features, truth, study.BUDGETS, certain_only=False)
    assert specs["persistence"] is None and specs["routed_current"] is None
    features["1"].update(persistence=[0.0] * 4, status="paired")
    a = order.evaluate(data[:2], features, specs, study.BUDGETS)
    assert np.array_equal(a["appearance"][0], a["persistence"][0])
    for b in study.BUDGETS:
        assert np.array_equal(a["appearance"][1][b], a["persistence"][1][b])


def test_shared_truth_warnings_do_not_double_count_reversals():
    rows = []
    for name, gate, new, prior in (
        ("x", "ambiguous", [1, 0, 0], [0, 1, 0]),
        ("y", "ambiguous", [1, 1, 0], [0, 0, 0]),
        ("h", "high", [1, 1, 1], [0, 0, 0]),
        ("l", "low", [1, 0, 0], [0, 0, 0]),
    ):
        for seed, a, b in zip(folds.SEEDS, new, prior, strict=True):
            rows.append(
                {
                    "seed": seed,
                    "name": name,
                    "group": "night",
                    "gate": gate,
                    "flags": (["new"] if a else []) + (["old"] if b else []),
                }
            )
    result = study.per_image(rows, "flags", "new", "old")
    assert result["known_error_delta"] == -2
    assert result["possible_error_delta"] == [-4, 0]
    assert result["ambiguous_changes"] == [{"name": "y", "group": "night", "warning_delta": 2}]
    with pytest.raises(ValueError):
        study.per_image(rows[:-1], "flags", "new", "old")


def test_duplicate_or_shared_episode_rejected_before_fit():
    rows, truth = fixture()
    with pytest.raises(ValueError, match="overlap"):
        study.trial(rows[:4], rows[-1:], 17, 0, truth, {}, {}, {})


def test_policy_never_bypasses_history_veto_or_existing_rgb_warning():
    rows = []
    table = {}
    for name, status, flags in (
        ("added", "missing", [study.PRIMARY]),
        ("released", "paired", [study.REF]),
        ("held", "near_duplicate", []),
        ("rgb", "missing", ["rgb"]),
    ):
        r = {
            "name": name,
            "group": "a",
            "gate": "high",
            "history": status,
            "kept": ["margin"],
            "seed": 17,
            "support": 100,
            "counts": [10, 20, 40],
            "camera": [1, 1, 10],
        }
        rows.append(r)
        table[17, name] = dict(r, flagged=flags)
    result = study.release(rows, table)
    assert result["screen"]["reports"] == result["replace"]["reports"] == 1
    assert result["extra_veto"]["reports"] == 0
    assert result["certain"]["reports"] == 2
    assert result["replace"]["screen_minus_arm"] == [0, 0]


def test_transfer_uses_only_a_training_stratum_and_never_splits_ties():
    values = [0.1, 0.1, 0.1, 0.9, 0.9]
    assert study.route_cut(values, [True] * 5) == {"n": 5, "count": 5, "cut": None}
    assert study.route_cut(values, [False] * 5) == {"n": 5, "count": 0, "cut": None}
    tied = study.route_cut(values, [True] + [False] * 4)
    assert tied["count"] == 1 and tied["cut"] == 0.9
    with pytest.raises(ValueError):
        study.route_cut(values, [1] * 5)


def test_match_routes_keeps_prior_warning_volume_within_each_history_stratum():
    rows = []
    for i in range(8):
        flags = [study.REF] if i == 0 else []
        scores = {k: (-i if k == study.REF else i) for k in study.ARMS}
        rows.append(
            {
                "name": str(i),
                "history": "paired" if i < 4 else "missing",
                "scores": scores,
                "raw": scores.copy(),
                "flagged": flags,
            }
        )
    # Percentiles can be tied despite different model margins.
    for row in rows:
        row["scores"][study.PRIMARY] = 1.0
    study.match_routes(rows)
    assert rows[0]["matched_route"] == [study.REF]
    assert study.PRIMARY in rows[3]["matched_route"]
    assert not any(r["matched_route"] for r in rows[4:])
