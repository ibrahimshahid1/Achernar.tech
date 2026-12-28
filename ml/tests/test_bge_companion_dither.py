"""Regression tests for the independent two-exposure dither check."""

import numpy as np
import pytest

from ml.eval.bge import companion_dither as method
from ml.eval.bge import companion_dither_study as study
from ml.eval.bge import companions
from ml.eval.bge import empirical_pupils as peer
from ml.eval.bge import sparse_pupils as sparse


def _station(dx=0.0, dy=0.0):
    rows = [
        dict(x=x + dx, y=y + dy, r=18.0, snr=12.0)
        for x, y in ((30.5, 31.3), (92.0, 50.0), (48.4, 101.2))
    ]
    values = np.zeros((160, 160), dtype=np.float32)
    exposure = companions.Exposure(values, np.zeros(values.shape, dtype=bool), rows, [])
    return peer.Station(exposure, rows, (), 10.0)


def test_dither_registrations_use_the_supplied_translation():
    before, after = _station(), _station(4.8, -3.2)
    matching = method._anchor_pairs((before, after), method.Dither(4.8, -3.2))
    assert len(matching) == 3
    for a, b in matching:
        assert b["x"] - a["x"] == pytest.approx(4.8)
        assert b["y"] - a["y"] == pytest.approx(-3.2)
    assert method._anchor_pairs((before, after), method.Dither(-4.8, 3.2)) == []


def test_detector_fixed_anchors_fail_a_valid_nonzero_dither():
    result = method.verify(_station(), _station(), method.Dither(4.8, -3.2))
    assert result.matches == []
    assert result.measurements == []
    assert result.reasons == {"insufficient_dither_support": 1}


def test_detector_fixed_companion_fails_even_with_moving_anchors(monkeypatch):
    q = peer.Candidate(42.0, 39.0, 18.0, 25000.0, 13.0, 15.0, (9.0, 8.0))
    proposal = sparse.Measurement(q, None)
    monkeypatch.setattr(
        sparse, "search", lambda *args: sparse.Decision((proposal, proposal), "accepted", 1, 0.0)
    )
    result = method.verify(_station(), _station(4.8, -3.2), method.Dither(4.8, -3.2))
    assert len(result.matches) == 3
    assert result.measurements == []
    assert result.reasons == {"companion_dither_disagreement": 3}


def test_fixed_shell_control_changes_only_the_independent_motion_metadata():
    args = dict(seed=1726475201, index=200, radius=26, ratio=0.12, distance=0.65)
    fixed, supplied, _ = study.exposures(**args, kind="fixed_shell")
    stationary, zero, _ = study.exposures(**args, kind="undithered_shell")
    assert len(fixed) == len(stationary) == 2
    assert [f.input_hashes() for f in fixed] == [f.input_hashes() for f in stationary]
    assert np.hypot(supplied.dx, supplied.dy) > 5.0
    assert zero.dx == zero.dy == 0.0
