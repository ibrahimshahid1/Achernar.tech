"""Tests for synthetic coarse-to-fine benchmark pairing and scoring."""

import json

import pytest

from ml.eval.bge import coarse_sweeps as coarse


def test_absolute_position_repeats_are_paired_and_fine_draw_is_fresh():
    field = coarse.FAMILIES["compact_gaussian"]
    args = field, coarse.SEEDS[0]
    initial = coarse.render_frame(*args, "coarse", 10000, 0)
    paired = coarse.render_frame(*args, "coarse", 10000, 0)
    fine = coarse.render_frame(*args, "fine", 10000, 0)
    recovery = coarse.render_frame(*args, "recovery", 10000, 0)
    assert initial.id == paired.id
    assert initial.input_hashes() == paired.input_hashes()
    assert len({frame.id for frame in (initial, fine, recovery)}) == 3
    assert len({frame.input_hashes()["image"] for frame in (initial, fine, recovery)}) == 3
    assert "p0_true" not in initial.metadata


def test_single_sweep_charges_every_scheduled_frame_and_failure_return():
    positions = coarse.grid(10000, 50)
    frames = [dict(position=p, frame_id=f"p{p}e{e}", hfr=None, star_count=0)
              for p in positions for e in range(coarse.EXPOSURES)]
    reply = dict(status="failed", reason="insufficient", best_position=None, positions=positions,
                 config={"initial_step_size": 50})
    outcome = coarse.grade(coarse.single_result(reply, 10000, frames), 10021)
    assert outcome["frame_count"] == 21
    assert outcome["travel"] == 600
    assert outcome["classification"] == "failed"
    assert outcome["requests"][0]["n_valid_positions"] == 0
    assert outcome["path"][0] == outcome["path"][-1] == 10000
    stages = coarse.stage_stats([dict(arms={"single_50": outcome}, p0_true=10021)], "single_50")
    assert stages["single"]["travel"] == 450
    assert stages["final_transfer"]["travel"] == 150


def test_wrong_and_starless_convergence_remain_visible():
    positions = coarse.grid(10000, 25)
    frames = [dict(position=p, frame_id=f"p{p}e{e}", hfr=1.5, star_count=2)
              for p in positions for e in range(coarse.EXPOSURES)]
    reply = dict(status="converged", reason=None, best_position=10004, positions=positions,
                 config={"initial_step_size": 25})
    result = coarse.single_result(reply, 10000, frames)
    assert coarse.grade(result, None)["classification"] == "false_starless"
    wrong = coarse.grade(result, 10033)
    assert wrong["classification"] == "wrong_stellar"
    assert wrong["error_steps"] == -29
    assert wrong["travel"] == 296
    assert coarse.grade(result, 10020)["classification"] == "accurate"


def test_replication_seeds_and_protocol_cannot_be_mixed(tmp_path, monkeypatch):
    out = tmp_path / "study"
    binary = tmp_path / "binary"
    binary.write_bytes(b"test")
    captured = []
    monkeypatch.setattr(coarse, "prepare_cache", lambda cache, seeds: captured.append(seeds))
    coarse.prepare(out, binary, binary, False, replication=True)
    assert captured == [coarse.REPLICATION_SEEDS]
    assert set(coarse.SEEDS).isdisjoint(coarse.REPLICATION_SEEDS)
    with pytest.raises(ValueError, match="Protocol"):
        coarse.prepare(out, binary, binary, False)
    lock = json.loads((out / "protocol.json").read_text())
    lock["starts_relative_nominal"][0] = 25
    (out / "protocol.json").write_text(json.dumps(lock))
    with pytest.raises(ValueError, match="protocol"):
        coarse.evaluate(out, binary, binary, "whole")


def test_foreign_or_duplicate_exposure_is_never_reused(tmp_path):
    path = tmp_path / "frame-cache.jsonl"
    row = dict(field="test", seed=1, stage="fine", position=121, exposure=1)
    row["frame_id"] = coarse.frame_key(**row)
    path.write_text((json.dumps(row)+"\n")*2)
    with pytest.raises(ValueError, match="Duplicate"):
        coarse.FrameCache(tmp_path, None, False)
    path.write_text(json.dumps(dict(row, position=122)))
    with pytest.raises(ValueError, match="inconsistent"):
        coarse.FrameCache(tmp_path, None, False)
