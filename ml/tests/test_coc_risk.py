"""Episode boundaries, camera-only decisions, strict thresholds and coverage accounting."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from ml.eval import coc_risk as risk
from ml.eval import coc_risk_inputs as inputs
from ml.train import coc_nested as nested


def test_nested_split_excludes_both_complete_groups_in_order():
    plan = {f"night{i}": i for i in range(5)}
    rows = [dict(sample_id=str(i), split_group=f"night{i % 5}") for i in range(10)]
    for a, b in nested.PAIRS:
        s = nested.inner_split(rows, plan, (a, b))
        assert s["excluded"] == [[str(a), str(a + 5)], [str(b), str(b + 5)]]
        assert s["fit"] == [str(i) for i in range(10) if i % 5 not in (a, b)]
    for p in ((1, 1), (2, 1), (False, 2), (1, 5)):
        with pytest.raises(ValueError):
            nested.inner_split(rows, plan, p)
    with pytest.raises(ValueError):
        nested.inner_split(rows + rows[:1], plan, (0, 2))


def test_exact_risk_boundaries_and_missing_support():
    # Exactly 30% blocked, 25 points of error on the remaining 28 pixels.
    at = risk.target([21, 7, 0, 0, 0, 0, 0, 0, 12])
    assert at["native_error"] == 25 and not at["risk"] and at["native_open"]
    severe = risk.target([20, 8, 0, 0, 0, 0, 0, 0, 12])
    assert severe["severe"] and not severe["high"]
    blocked = risk.target([0, 0, 0, 0, 0, 0, 0, 0, 20])
    assert blocked["risk"] and not blocked["native_open"] and blocked["native_error"] is None
    undefined = risk.target([0, 0, 10, 0, 0, 0, 0, 0, 0])
    assert undefined["risk"] is None and undefined["native_error"] is None
    for counts in ([-1] * 9, [0] * 9, [1.0] * 9, [1] * 8, [100000] * 9):
        with pytest.raises(ValueError):
            risk.target(counts)


def test_camera_uses_only_original_obstructions_and_publisher_content():
    x = torch.zeros((21, 128, 128))
    active = torch.zeros((128, 128), dtype=torch.bool)
    active[:10, :10] = True
    x[2, :3, :10] = 1.0
    now = x[:3].clone()
    past = now.clone()
    past[1, :5] = 2.0
    past[2] = 5.0
    view = inputs.camera(x, now, past, active)
    assert (view["blocked"], view["cloud"]) == (30, 20)
    assert view["features"]["fraction_difference"] == pytest.approx(2 / 7)
    assert view["features"]["sky_disagreement"] == pytest.approx(2 / 7)
    assert risk.predictors(view) is not None
    past[:, ~active] = 500.0
    assert inputs.camera(x, now, past, active) == view
    x[2, 4, 1] = 1.0
    assert risk.predictors(inputs.camera(x, now, past, active)) is None
    x[2] = 1.0
    assert risk.predictors(inputs.camera(x, now, past, active)) is None
    assert risk.predictors(None) is None
    with pytest.raises(ValueError):
        inputs.camera(x, now, past, active.float())
    with pytest.raises(ValueError):
        inputs.camera(x, now, past, torch.zeros_like(active))
    with pytest.raises(ValueError):
        risk.predictors(dict(view, cloud=70))


def test_standardized_fit_is_deterministic_with_degenerate_features():
    y = np.tile([0.0, 1.0, 0.0, 0.0, 0.0], 20)
    z = np.ones((100, 4))
    fit = risk.logistic(z, y)
    assert fit["gradient"] < 1e-8
    np.testing.assert_allclose(fit["coef"], [np.log(0.25), 0.0, 0.0, 0.0, 0.0])
    varying = np.column_stack([y, y * 0.0, y * 7])
    m = risk.logistic(varying, y)
    assert m == risk.logistic(varying, y) and m["coef"][1] > 0
    assert m["coef"][1] == pytest.approx(m["coef"][3])
    with pytest.raises(ValueError):
        risk.logistic(varying, np.zeros(100))
    with pytest.raises(ValueError):
        risk.logistic(varying * np.nan, y)


def fake(prefix, i):
    features = dict.fromkeys(inputs.NAMES, 0.0)
    features["visible_uncertainty"] = i % 10 / 10
    features["brightness"] = i / 100.0
    features["blocked_fraction"] = i % 15 / 100.0
    view = dict(support=100, blocked=i % 15, cloud=0, features=features)
    truth = [100, 0, 0, 0, 0, 0, 0, 0, 0] if i % 10 < 7 else [0, 0, 0, 100, 0, 0, 0, 0, 0]
    return dict(
        name=prefix + str(i),
        group=prefix + str(i // 5),
        mask="public",
        camera=view,
        counts={inputs.REFERENCES[-1]: truth},
    )


def test_held_out_labels_cannot_change_reporting_or_thresholds():
    a, b = ([fake(tag, k) for k in range(100)] for tag in ("a", "b"))
    altered = deepcopy(b)
    for row in altered:
        del row["counts"]
    reports, fit = risk.decisions(a, b)
    assert (reports, fit) == risk.decisions(a, altered)
    with pytest.raises(ValueError, match="Overlapping"):
        risk.decisions(a, a)
    for row in altered:
        row["group"] = a[0]["group"]
    with pytest.raises(ValueError, match="Overlapping"):
        risk.decisions(a, altered)
    # Other test examples may change sorting, never the online decision.
    one, second_fit = risk.decisions(a, b[:1])
    assert second_fit["model"] == fit["model"]
    assert one[0]["scores"] == reports[0]["scores"]
    assert ("screen" in one[0]["keep"]) == ("screen" in reports[0]["keep"])


def test_matched_comparisons_count_support_and_reject_data_drift():
    a, b = ([fake(tag, k) for k in range(100)] for tag in ("a", "b"))
    b[0].update(mask=None, camera=None)
    rows = []
    for seed in (17, 18, 19):
        block, _ = risk.apply(a, b, seed, 0)
        rows.extend(block)
    report = risk.summary_table(rows)
    assert report["unsupported_geometry"] == 3
    assert report["arms"]["base"]["reports"] == 297
    screen = report["arms"]["screen"]
    assert screen["unsafe"] < report["arms"]["base"]["unsafe"]
    assert all(report["arms"][k + "_matched"]["reports"] == screen["reports"] for k in risk.CONTROL)
    assert report["arms"]["fraction_difference"]["reports"] == 297
    assert report["comparisons"]["base/risk"]["net"] == -screen["risk_removed"]
    with pytest.raises(ValueError):
        risk.summary_table(rows[:-1])
    bad = deepcopy(rows)
    item = next(r for r in bad if "visible_uncertainty_matched" in r["keep"])
    item["keep"].remove("visible_uncertainty_matched")
    with pytest.raises(ValueError, match="Unmatched"):
        risk.summary_table(bad)


def test_rank_ties_only_affect_descriptive_controls():
    ids = ["frame-2", "frame-1", "frame-3"]
    assert risk.threshold([0.0] * 50) == 0.0
    values = [0.0, 0.0, 0.0]
    x = risk.ordered(values, ids)
    y = risk.ordered(values, ids[::-1])
    assert [ids[k] for k in x] == [ids[::-1][k] for k in y]
    with pytest.raises(ValueError):
        risk.ordered(values, ids[:2])
