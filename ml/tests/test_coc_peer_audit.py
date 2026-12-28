"""Regression tests for separating shared errors from ordinary disagreement."""

from __future__ import annotations

import numpy as np
import pytest

from ml.eval import coc_campaign as c
from ml.eval import coc_peer_audit as audit
from ml.eval import coc_swarm as swarm


def readings(labels):
    first = tuple(np.array([row], np.uint8) for row in labels[:3])
    fourth = np.array([labels[3]], np.uint8)
    a, b, third = first
    same = (a == b) & (a == third)
    layers = swarm.adjudicate([(x, np.ones_like(x, bool)) for x in (*first, fourth)])
    return audit.Votes(first, same, same, layers)


def test_explain_majority_error_and_adjudicator_change():
    # Unanimous wrong and preserved, unanimous wrong and fixed, all wrong with
    # dissent, majority right and reversed, and a correct four-way match.
    reader = readings(([1, 1, 1, 0, 0], [1, 1, 1, 0, 0], [1, 1, 2, 1, 0], [1, 0, 1, 1, 0]))
    truth = np.zeros((1, 5), np.uint8)
    result = dict(zip(audit.METRICS, [v[0].tolist() for v in audit.events(reader, truth)], strict=True))
    assert result["shared_wrong"] == [True, True, False, False, False]
    assert result["all_wrong_with_dissent"] == [False, False, True, False, False]
    assert result["shared_wrong_after_adjudication"] == [True, False, False, False, False]
    assert result["majority_fixed"] == [False, True, False, False, False]
    assert result["majority_regressed"] == [False, False, False, True, False]


def test_dependence_conditions_on_reference_class_and_control_mask():
    reader = readings(([1, 1, 0, 0, 0],) * 4)
    truth = np.array([[0, 0, 0, 1, 1]], np.uint8)
    control = np.array([[True, True, True, True, False]])
    observed, expected = audit.dependence(truth, reader, control)
    assert observed == [[0, 2, 0], [1, 0, 0], [0, 0, 0]]
    assert expected[0][1] == pytest.approx(3 * (2 / 3) ** 3)
    assert expected[1][0] == 1
    assert np.trace(expected) == 0


def test_routes_use_displayed_anchors_and_abstain_at_far_or_edge_pixels():
    active = np.ones((96, 96), bool)
    displayed = np.full_like(active, c.UNKNOWN, dtype=np.uint8)
    uniform = np.zeros_like(displayed)
    all_sure = np.ones_like(active)
    reader = audit.Votes(
        (uniform, uniform, uniform), all_sure, all_sure, swarm.adjudicate([(uniform, all_sure)] * 4)
    )
    edge = audit.geom_edge(active)
    no_anchors, _, _ = audit.routes(reader, displayed, edge)
    assert np.all(no_anchors["complete"] == 0)
    assert np.all(no_anchors["guarded_strict"] == c.UNKNOWN)
    displayed[20, 20] = 0
    routes, nearest, distance = audit.routes(reader, displayed, edge)
    assert np.all(nearest == 0)
    assert routes["guarded_strict"][30, 30] == 0
    assert routes["guarded_strict"][2, 20] == c.UNKNOWN
    assert routes["guarded_strict"][70, 70] == c.UNKNOWN
    assert distance[70, 70] > 64
    displayed[20, 20] = 1
    mismatch, _, _ = audit.routes(reader, displayed, edge)
    assert mismatch["guarded_strict"][30, 30] == c.UNKNOWN
    assert mismatch["local_nearest"][30, 30] == 1


def test_robustness_equal_weights_whole_episodes_and_keeps_no_control_separate():
    result = audit.robustness([(9, 10), (0, 90), (0, 0)])
    assert result["episodes"] == 2
    assert result["pooled"] == pytest.approx(0.09)
    assert result["episode_mean"] == pytest.approx(0.45)
    assert result["leave_one_episode_out_pooled_range"] == [0, 0.90]
    assert result["episode_resample_pooled_95pct"] == [0, 0.90]
    assert audit.robustness([(0, 0)]) == {"episodes": 0}
    with pytest.raises(ValueError):
        audit.robustness([(5, 4)])
