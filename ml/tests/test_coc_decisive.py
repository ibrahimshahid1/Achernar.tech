"""Integer decision boundaries, manual marks and hidden survey controls."""

from __future__ import annotations

import random

import numpy as np
import pytest

from ml.eval import coc_campaign as campaign
from ml.eval import coc_decisive as audit


def row(base, n, cold, registered):
    def mode(ratio):
        return {"predictions": {"q3_span100": {"ratio": ratio}} if ratio else {}}

    return {
        "support": n,
        "counts": base,
        "modes": {"cold_existing": mode(cold), "registered": mode(registered)},
    }


def exhaustive(base, added, n, cold, registered, visible_only=0):
    result = {}
    for sky in range(base[0], n + 1):
        for cloud in range(base[1], n - sky - base[2] + 1):
            actual = [sky, cloud, n - sky - cloud]

            def bad(arm, actual=actual, sky=sky, cloud=cloud):
                if arm is None:
                    return 0
                p, q = arm
                return int(
                    10 * actual[2] > 3 * n or 4 * abs(p * (sky + cloud) - q * cloud) > q * (sky + cloud)
                )

            delta = bad(cold) - bad(registered)
            cost = sum(max(0, k + x - t) for k, x, t in zip(base, added, actual, strict=True))
            spare = sum(max(0, t - k - x) for k, x, t in zip(base[:2], added[:2], actual[:2], strict=True))
            cost += max(0, visible_only - spare)
            result[delta] = min(cost, result.get(delta, n))
    return result


def test_ranges_and_retractions_match_all_completions():
    rng = random.Random(115)
    for _ in range(240):
        n = rng.randint(1, 20)
        groups = [0] * 7
        for _ in range(n):
            groups[rng.randrange(7)] += 1
        base, added = groups[:3], groups[3:6]
        cold, registered = rng.choice(
            [(None, (0, 1)), ((1, 1), None), ((1, 4), (3, 4)), ((3, 10), (3, 10)), ((2, 3), (1, 7))]
        )
        result = audit.assess(row(base, n, cold, registered), added)
        assert result["minimum_retractions"] == exhaustive(base, added, n, cold, registered)
        v = rng.randint(0, groups[-1])
        result = audit.assess(row(base, n, cold, registered), added, v)
        assert result["minimum_retractions"] == exhaustive(base, added, n, cold, registered, v)


def test_exactly_at_both_limits_counts_as_good():
    result = audit.assess(row([0, 0, 0], 40, (0, 1), None), [21, 7, 12])
    assert result["delta"] == [0]
    assert result["minimum_retractions"] == {0: 0, 1: 1}
    with pytest.raises(ValueError, match="Invalid proposed"):
        audit.assess(row([21, 7, 12], 40, (0, 1), None), [0, 0, 1])


def test_consensus_needs_certainty_and_erodes_class_boundaries():
    first = {"base": 0, "sure": True, "paint": [], "note": "a"}
    second = {**first, "paint": [[0, False, "r", 100, 0, 200, 511], [1, True, "r", 250, 0, 350, 511]]}
    result = audit.agreement((first, second))
    assert result[120, [96, 97, 180, 201, 203, 204, 246, 247, 290, 353, 354]].tolist() == [
        0,
        255,
        255,
        255,
        255,
        0,
        0,
        255,
        255,
        255,
        0,
    ]


def test_hidden_controls_never_replace_known_or_outside_pixels():
    record = row([1, 1, 0], 3, (0, 1), None)
    record["cold_minus_registered_bad"] = [1]
    active = np.array([[True, True], [False, True]])
    truth = np.array([[0, 1], [255, 255]], dtype=np.uint8)
    marks = np.array([[2, 1], [1, 0]], dtype=np.uint8)
    result = audit.review(record, active, truth, marks)
    assert result["added"] == [1, 0, 0]
    assert result["control"] == [[0, 0, 1], [0, 1, 0], [0, 0, 0]]


def test_blind_revision_scope_and_only_operator_marks():
    active = np.zeros((512, 512), bool)
    active[0, 1:5] = True
    entry = audit.entry("001", active, b"current", b"prior")
    items = {"001": entry}
    assert np.array_equal(campaign.allowed_mask(entry), active)
    item = {"id": "001", "key": entry["key"], "runs": [[1, 2, 0]], "proposals": []}
    draft = {
        **campaign.empty(),
        "schema": campaign.OPERATOR_SCHEMA,
        "revision": audit.revision(items),
        "items": [item],
    }
    layer = audit.manual(draft, items)["001"]
    assert layer[0, :5].tolist() == [255, 0, 0, 255, 255]
    assert audit.manual({**draft, "items": []}, items) == {}
    with pytest.raises(ValueError, match="matching independent"):
        audit.manual({**draft, "revision": campaign.REVISION}, items)
    with pytest.raises(ValueError, match="matching independent"):
        audit.manual(draft, {"001": audit.entry("001", active, b"current", b"changed")})
    item["proposals"] = [[3, 1, 1]]
    with pytest.raises(ValueError, match="suggested marks"):
        audit.manual(draft, items)
    item["proposals"] = []
    item["runs"] = [[0, 2, 0]]
    with pytest.raises(ValueError, match="locked"):
        audit.manual(draft, items)


def test_visible_pixels_do_not_imply_clear_and_conflicts_stay_unknown():
    record = row([0, 0, 0], 5, (0, 1), None)
    record["cold_minus_registered_bad"] = [0, 1]
    active = np.ones(5, bool)
    truth = np.full(5, 255, dtype=np.uint8)
    marks = np.array([0, 255, 255, 1, 2], dtype=np.uint8)
    vis = np.array([0, 0, 2, 2, 0], dtype=np.uint8)
    result = audit.review(record, active, truth, marks, vis)
    assert result["added"] == [1, 0, 1]
    assert result["conflicts"] == 2
    assert result["visible_only"] == 1
    assert result["delta"] == [0, 1]
    vis[3] = 1
    with pytest.raises(ValueError, match="Expected visibility"):
        audit.review(record, active, truth, marks, vis)


def test_single_class_or_no_overlap_cannot_pass_both_visibility_controls():
    common = {
        "delta": [0],
        "survey": [0, 1],
        "open": 3,
        "added": [1, 0, 0],
        "visible_only": 1,
        "control": [[5, 0, 0], [0, 0, 0], [0, 0, 2]],
    }
    checks = [[[1, 0], [0, 1]], [[1, 0], [0, 0]], [[0, 0], [0, 0]], [[0, 0], [1, 0]]]
    rows = [dict(common, id=i, visibility_control=cm) for i, cm in enumerate(checks)]
    keys = ["control", "visibility_control"]
    assert audit.screened_rows(rows, keys)[0] == [0, 1]
    accepted, summary = audit.screened_rows(rows, keys, both=True)
    assert accepted == [0]
    assert summary["added"] == 2
    assert summary["bad_delta"] == [0, 3]
