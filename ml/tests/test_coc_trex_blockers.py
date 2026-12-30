"""Independent TREx predicate results preserve the frozen eligibility checks."""
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
import torch

from ml.eval import coc_trex_blockers as audit


def test_all_predicates_run_after_early_failure(monkeypatch):
    called = []

    def result(name, value):
        def check(*_):
            called.append(name)
            return value
        return check

    monkeypatch.setattr(audit.sky.integrity, "screen", result("initial", "near_duplicate"))
    monkeypatch.setattr(audit.sky.motion, "estimate", result("outer", dict(supported=False, dx=0, dy=0)))
    monkeypatch.setattr(audit.sky, "smoothed_copy", result("smooth", True))
    monkeypatch.setattr(audit.sky, "core_shift", result("core", (1, 0)))
    monkeypatch.setattr(audit.sky.evidence, "response_distance", result("response", 1.5))
    predicates = audit.image_checks(None, None, exact_duplicate=False)["predicates"]
    assert called == ["initial", "outer", "smooth", "core", "response"]
    assert predicates == dict(exact_duplicate=None, luma_support=None, initial_duplicate="near_duplicate",
                              outer_alignment="unverified_alignment", smoothed_duplicate="near_duplicate",
                              core_alignment="core_misaligned", response="response_copy")
    assert audit.first_decision(predicates) == "near_duplicate"
    assert audit.first_decision(predicates, audit.DUPLICATE_CHECKS) == "unverified_alignment"


def test_guard_removals_keep_joint_failures_separate():
    def row(**vetoes):
        predicates = dict.fromkeys(audit.CHECKS) | vetoes
        return dict(predicates=predicates, first_decision=audit.first_decision(predicates))

    summary = audit.summarize([
        row(), row(initial_duplicate="near_duplicate"),
        row(initial_duplicate="near_duplicate", smoothed_duplicate="near_duplicate"),
        row(initial_duplicate="near_duplicate", smoothed_duplicate="near_duplicate", response="response_copy"),
        row(core_alignment="unverified_core"),
    ])
    clear = summary["image_clear"]
    assert clear["frozen"] == 1
    assert clear["skip_initial_duplicate"] == 2
    assert clear["skip_both_near_duplicates"] == 3
    assert clear["skip_only"]["core_alignment"] == 2
    assert clear["skip_only"]["response"] == 1
    assert clear["skip_both_near_duplicates_and_one_other"]["response"] == 4
    assert summary["independent_checks"]["response"] == {"pass": 4, "response_copy": 1}


def test_escapes_neither_bad_metadata_nor_bad_link():
    when = datetime(2024, 1, 1, tzinfo=timezone.utc)
    rgb = torch.full((3, audit.sky.SIZE, audit.sky.SIZE), .2)
    prior = audit.sky.base.Exposure("prior", "test", "shape", when, rgb)
    now = replace(prior, identifier="now", captured=when + timedelta(seconds=3), rgb=rgb+.01)
    frames = {r.identifier: r for r in (now, prior)}
    index = {r.identifier: audit.sky.evidence.Capture(
        r.identifier, r.camera, r.geometry, r.captured.isoformat(), audit.sky.evidence.pixels(r.rgb)
    ) for r in frames.values()}
    row = dict(id="now", previous_id="prior", camera="test", content="near_duplicate", age=3)
    assert audit.inspect(row, frames, index)["first_decision"] == "near_duplicate"
    with pytest.raises(ValueError, match="Unverified capture"):
        audit.inspect(dict(row, age=4), frames, index)
    with pytest.raises(ValueError, match="Unverified capture"):
        audit.inspect(row, dict(frames, now=replace(now, rgb=rgb+.02)), index)


def test_unverified_response_fails_closed(monkeypatch):
    def fail(*_):
        raise np.linalg.LinAlgError("degenerate fit")
    rgb = torch.zeros((3, audit.sky.SIZE, audit.sky.SIZE))
    monkeypatch.setattr(audit.sky.evidence, "response_distance", fail)
    measured = audit.image_checks(rgb, rgb, exact_duplicate=True)
    assert measured["response_distance_dn"] is None
    assert measured["predicates"]["response"] == "unverified_response"
    assert audit.first_decision(measured["predicates"]) == "duplicate"
    assert audit.first_decision(measured["predicates"], ("exact_duplicate",)) == "insufficient_pixels"
