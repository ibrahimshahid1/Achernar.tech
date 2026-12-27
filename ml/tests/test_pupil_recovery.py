"""Separate catalog position, fragment count, and stellar width."""

from __future__ import annotations

import pytest

from ml.eval.bge import pupil_association as study
from ml.eval.bge import pupil_recovery as recovery


def star(x, hfr=8.5):
    return dict(x=x, y=34.0, hfr_px=hfr)


def pupils():
    return [dict(star(x, 13.0), r=20.0) for x in (20.0, 85.0, 160.0)]


def test_only_refit_changes_width_and_collapses_a_duplicate():
    raw = [star(5), star(8, 10), star(100, 9), star(196)]
    fallback = [star(16), star(19, 10), star(100, 9), star(195)]
    for n in range(3):
        assert recovery.reconcile(raw, fallback, pupils()[:n]) == (fallback, fallback, {})
    centered, fitted, changes = recovery.reconcile(raw, fallback, pupils())
    assert changes == {0: [0, 1], 1: [2]}
    assert centered == [star(20), star(20, 10), star(85, 9), star(195)]
    assert fitted == [star(20, 13), star(85, 13), star(195)]
    assert raw[0] == star(5) and fallback[0] == star(16)
    assert recovery.reconcile([], [], pupils()) == ([], [], {})


def test_a_compact_peak_or_competing_rim_protects_all_measurements():
    rows = [star(10), star(21, 3)]
    assert recovery.reconcile(rows, rows, pupils()) == (rows, rows, {})
    rings = pupils()
    rings[1]["x"] = 50
    rows = [star(8), star(35), star(52)]
    assert recovery.reconcile(rows, rows, rings) == (rows, rows, {})
    with pytest.raises(ValueError, match="change"):
        recovery.reconcile(rows, rows[:1], rings)
    rings[0]["r"] = float("nan")
    with pytest.raises(ValueError, match="Invalid"):
        recovery.reconcile(rows, rows, rings)


def test_ranked_association_reports_loss_and_width_regression_separately():
    truth = [dict(x=20.0, y=34.0, hfr_true_px=8.5), dict(x=80.0, y=34.0, hfr_true_px=8.5)]
    before = study.score([star(20), star(80)], truth)
    after = study.score([star(20, 14), star(20, 14)], truth)
    c = study.summary([dict(truth=2, arms=dict(original=before, test=after))])["arms"]["test"]
    assert (c["lost"], c["gained"], c["matches"], c["unmatched"]) == (1, 0, 1, 1)
    assert (c["common_worse"], c["newly_outside10"], c["over50"]) == (1, 1, 1)


def test_generated_development_cases_ignore_truth_until_scoring():
    cases = study.examples(1726441121)
    group, blank = next(cases)
    assert group == "blank" and not blank.sources
    assert all(not arm for arm in study.measure(blank)[0].values())
    kind, frame = next(cases)
    assert kind == "ridge" and frame.sources
    arms, _ = study.measure(frame)
    original = [x["hfr_px"] for x in arms["original"]]
    assert original and len(arms["refit"]) <= len(original)
    for k in ("core", "annulus", "exempt", "centers"):
        assert [s["hfr_px"] for s in arms[k]] == original
    frame.metadata.pop("split")
    with pytest.raises(ValueError, match="development"):
        study.measure(frame)
