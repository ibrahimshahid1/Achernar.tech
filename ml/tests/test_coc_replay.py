"""Synthetic tests for common E8 replay plumbing and the loss-weight control."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from ml.eval import coc_integrity, coc_obstruction, coc_replay, coc_weights
from ml.train import coc_temporal


def test_weight_offsets_use_the_frozen_inverse_root_and_both_directions():
    log_weights = coc_weights.log_class_weights([100, 100, 1])
    torch.testing.assert_close(log_weights, torch.tensor([.1, .1, 1.]).log())
    weighted = torch.tensor([[0., 0., 1.]])
    equal = torch.tensor([[1., 0., 0.]])
    scores = {
        "weighted_current": weighted, "weighted_temporal": weighted,
        "equal_current": equal, "equal_temporal": equal,
    }
    actual = coc_weights.offset_counts(scores, np.array([2]), log_weights, 300, None)
    assert actual["remove_current"] == actual["remove_temporal"] == [0, 0, 0, 0, 0, 0, 1, 0, 0]
    assert actual["add_current"] == actual["add_temporal"] == [0, 0, 0, 0, 0, 0, 0, 0, 1]


@pytest.mark.parametrize("counts", [
    (1, 2), (1, 2, 3, 4), (1, 0, 2), (-1, 2, 3), (1, float("nan"), 3),
    (1, float("inf"), 3), (1, 10**400, 3), (True, 2, 3), (1, "4", 3),
])
def test_weight_counts_reject_bad_domain(counts):
    with pytest.raises(ValueError, match="three finite positive"):
        coc_weights.log_class_weights(counts)


@pytest.mark.parametrize("age", [0, -1, coc_temporal.MAX_AGE + 1, float("nan")])
def test_weight_offsets_return_original_before_reading_unusable_head_scores(age):
    original = [1, 0, 0, 0, 1, 0, 0, 0, 1]
    counts = coc_weights.offset_counts({}, None, None, age, original)
    assert counts == dict.fromkeys(coc_weights.ALTERNATIVES, original)


@pytest.fixture
def receipt(tmp_path):
    study = tmp_path / "study.py"
    guard = tmp_path / "guard.py"
    study.write_text("# frozen study\n")
    guard.write_text("# frozen guard\n")
    provenance = coc_replay.source_receipt(study, (("guard", guard),))
    assert provenance["source"] == hashlib.sha256(study.read_bytes()).hexdigest()
    assert provenance["replay_source"] == hashlib.sha256(Path(coc_replay.__file__).read_bytes()).hexdigest()
    assert provenance["guard"] == hashlib.sha256(guard.read_bytes()).hexdigest()
    folders = coc_replay.trial_folders(tmp_path, 17)
    for folder in folders:
        folder.mkdir(parents=True)
        (folder / "trial.json").write_text(json.dumps({"folder": folder.name}))
    paths = [folder / "trial.json" for folder in folders]
    report = dict(seed=17, **provenance, receipts=[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths],
                  final_test_used=False, runtime_eligible=False, cv=[], validation=[])
    dest = tmp_path / "integrity" / "17.json"
    dest.parent.mkdir()
    dest.write_text(json.dumps(report))
    return dest, report, provenance, paths


@pytest.mark.parametrize("bad_key", ["source", "replay_source", "guard", "final_test_used", "receipts"])
def test_corrupted_replay_provenance_is_rejected(receipt, bad_key):
    dest, report, provenance, _ = receipt
    runs = dest.parent.parent
    assert coc_replay.load_receipt(runs, "integrity", 17, provenance) == report
    dest.write_text(json.dumps({**report, bad_key: True}))
    with pytest.raises(ValueError, match="replay receipt mismatch"):
        coc_replay.load_receipt(runs, "integrity", 17, provenance)


def test_replacing_a_frozen_e8_trial_invalidates_replay_receipt(receipt):
    dest, _, provenance, paths = receipt
    paths[-1].write_text("{}")
    with pytest.raises(ValueError, match="replay receipt mismatch"):
        coc_replay.load_receipt(dest.parent.parent, "integrity", 17, provenance)


def test_match_frames_orders_receipts_and_rejects_wrong_cold_start_metadata():
    targets = [
        dict(sample_id="paired", split_group="a", camera_era="era", change=.25),
        dict(sample_id="missing", split_group="b", camera_era="era", change=0.),
    ]
    frames = [
        dict(name="missing", group="b", era="era", age=0, change=0.),
        dict(name="paired", group="a", era="era", age=300, change=.25),
    ]
    history = {"paired": {"seconds": 300}, "missing": None}
    assert coc_replay.match_frames(frames, targets, history) == frames[::-1]
    with pytest.raises(ValueError, match="target metadata changed"):
        coc_replay.match_frames([dict(frames[0], age=300), frames[1]], targets, history)
    with pytest.raises(ValueError, match="evaluation size"):
        coc_replay.match_frames([frames[1], frames[1]], targets, history)


@pytest.mark.parametrize("study, references", [
    (coc_obstruction, coc_obstruction.REFERENCE),
    (coc_integrity, coc_integrity.REFERENCES),
    (coc_weights, coc_weights.REFERENCE),
])
def test_shared_assessment_preserves_separate_study_reports(monkeypatch, tmp_path, study, references):
    name = study.__name__.rsplit("_", 1)[-1]
    targets = [
        dict(sample_id="2020-01-01-a", split_group="a", camera_era="era", change=0.),
        dict(sample_id="2020-01-02-b", split_group="b", camera_era="era", change=.3),
    ]
    history = {targets[0]["sample_id"]: None, targets[1]["sample_id"]: {"seconds": 300}}
    matrix = [1, 0, 0, 0, 1, 0, 0, 0, 1]
    changed = [0, 1, 0, 0, 1, 0, 0, 0, 1]
    arms = ("original", *references[1:])
    scores = np.asarray([[[matrix for _ in arms] for _ in targets]])
    monkeypatch.setattr(coc_replay.folds, "SEEDS", (17,))
    monkeypatch.setattr(coc_replay.summary, "collect", lambda *_: (targets, arms, scores, history))
    frames = []
    for target, age in zip(targets, (0, 300), strict=True):
        keys = dict(name=target["sample_id"], group=target["split_group"], era="era", age=age,
                    change=target["change"])
        counts = dict.fromkeys(study.NAMES, matrix)
        if study is coc_integrity:
            keys["rejected"] = dict.fromkeys(coc_integrity.CHALLENGES, "missing" if age == 0 else None)
            if age:
                counts["routed_offset"] = changed
                keys["rejected"]["offset"] = "near_duplicate"
        elif age:
            counts[study.ALTERNATIVES[0]] = changed
        frames.append(dict(keys, counts=counts))
    monkeypatch.setattr(coc_replay, "load_receipt", lambda *_: {"cv": frames[::-1], "validation": frames[::-1]})
    study.assess(tmp_path, tmp_path, tmp_path)
    result = json.loads((tmp_path / f"{name}.json").read_text())
    assert list(result) == ["cv", "validation", "seeds", "runtime_eligible", "final_test_used"]
    for key in ("cv", "validation"):
        report = result[key]
        assert list(report["all"]["arms"]) == list(study.NAMES)
        assert report["post_hoc"] is True
        assert report["all"]["arms"]["original"]["confusion"] == [[2, 0, 0], [0, 2, 0], [0, 0, 2]]
        assert report["by_slice"]["absent"]["images"] == 1
        if study is coc_obstruction:
            assert report["positive_signal"] is False
            assert "corroborated-minus-equal_temporal" in report["comparisons"]
        elif study is coc_integrity:
            assert report["integrity"]["offset"] == {"missing": 1, "near_duplicate": 1}
            assert "routed_screened_offset-minus-routed_offset" in report["comparisons"]
        else:
            assert "remove_temporal-minus-equal_temporal" in report["comparisons"]
