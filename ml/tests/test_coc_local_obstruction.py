"""Regression checks for native patch measurements and nested calibration."""

from __future__ import annotations

import json

import numpy as np
import pytest

from ml.eval import coc_local_obstruction as study
from ml.eval import coc_local_obstruction_features as patch
from ml.eval import coc_local_obstruction_metrics as stats


def test_patch_ignores_outside_camera_and_retains_native_detail():
    active = np.zeros((512, 512), dtype=bool)
    active[64:320, 64:320] = True
    rgb = np.full((512, 512, 3), 110, dtype=np.uint8)
    rgb[128:184:2, 96:246:2] = 250
    changed = rgb.copy()
    changed[~active] = 255
    edge = patch.footprint_distance(active)
    (y, x), arm = patch.features(rgb, active, "exposure", edge)
    _, outside = patch.features(changed, active, "exposure", edge)
    assert y.size == active.sum() // 16
    assert np.all(y % 4 == y[0] % 4) and np.all(x % 4 == x[0] % 4)
    assert all(np.array_equal(arm[k], outside[k]) for k in arm)
    assert arm["native"].shape[1] == arm["coarse128"].shape[1] == len(patch.PATCH_COLUMNS)
    visible_texture = patch.PATCH_COLUMNS.index("relative_std_fine")
    assert arm["native"][:, visible_texture].max() > arm["coarse128"][:, visible_texture].max()


def test_sampling_cannot_select_unknown_or_exceed_class_cap():
    y = np.hstack([np.full(200, i, dtype=np.uint8) for i in (0, 1, 2, 255)])
    ix = study.pick_samples(y, "immutable")
    assert np.bincount(y[ix]).tolist() == [64, 64, 64]
    assert np.array_equal(ix, study.pick_samples(y, "immutable"))


def test_capture_cutoffs_only_consume_nested_out_of_episode_scores():
    frames = [
        study.Frame(f"image{i}", f"episode{i}", i % 5, "era", "mask", None, {}, None, None) for i in range(25)
    ]
    outer = 0
    scores, hist = {}, {}
    for f in range(1, 5):
        key = (outer, f), f
        scores[key] = {r.name: {k: f / 10 for k in study.METHODS} for r in frames if r.fold == f}
        h = np.zeros(stats.BINS, dtype=np.int64)
        h[100] = 98
        h[200] = 2
        hist[key] = {k: h for k in study.METHODS}
    # A misleading score for a frame in the held-out fold must never enter.
    scores[(outer,), outer] = {"image0": {k: 1.0 for k in study.METHODS}}
    cut = study.cuts(frames, scores, hist, outer)
    assert cut["calibration_parts"] == [[0, 1], [0, 2], [0, 3], [0, 4]]
    assert cut["calibration_images"] == 20
    assert set(cut["image"].values()) == {0.4}
    assert set(cut["pixel"].values()) == {100}
    scores[(0, 1), 1]["image0"] = {k: 1.0 for k in study.METHODS}
    with pytest.raises(ValueError, match="Leaked"):
        study.cuts(frames, scores, hist, outer)


def test_matched_warnings_use_exact_original_count_without_outcomes():
    arms = ("native", "texture")
    rows = [
        {
            "name": str(i),
            "episode": "one",
            "fold": 0,
            "gate": "high",
            "scores": {"native": i, "texture": 29 - i},
            "prospective": {"texture": i > 26},
            "rank": {},
            "top10": {},
            "texture_count": {},
        }
        for i in range(30)
    ]
    rows.append({"name": "no geometry", "fold": 0, "scores": None, "prospective": {"texture": True}})
    counts = stats.ranking(rows, arms)
    assert counts[0] == {"available": 30, "top10": 3, "texture_count": 3}
    assert [r["name"] for r in rows[:30] if r["top10"]["native"]] == ["27", "28", "29"]
    assert [r["name"] for r in rows[:30] if r["texture_count"]["texture"]] == ["0", "1", "2"]
    for authored in rows[:30]:
        authored["gate"] = "low"
    stats.ranking(rows, arms)
    assert [r["name"] for r in rows[:30] if r["top10"]["native"]] == ["27", "28", "29"]


def test_histogram_auc_and_paired_resampling_keep_class_support():
    y = np.array([0, 1, 2, 2, 255], np.uint8)
    p = stats.score_bins(np.array([0.0, 0.5, 0.5, 1.0, 1.0]))
    h = stats.histogram(p, y)
    assert h.sum(1).tolist() == [1, 1, 2]
    assert stats.auc(h[2], h[0]) == 1
    assert stats.auc(h[2], h[1]) == 0.75
    delta = stats.paired_delta({"a": (2, 4), "b": (-2, 2), "c": (0, 0)})
    assert delta["change_pp"] == 0
    assert delta["episodes"] == 2
    assert delta["leave_one_episode_pp"] == [-100, 50]


def test_texture_missing_geometry_is_scored_as_a_separate_outcome(monkeypatch):
    data = {
        "dev_only": True,
        "runtime_eligible": False,
        "final_test_used": False,
        "rows": [
            {
                "name": "missing",
                "group": "night",
                "fold": 0,
                "seed": k,
                "gate": "missing",
                "scores": None,
                "flagged": ["persistence"],
            }
            for k in study.folds.SEEDS
        ],
        "features": {},
    }
    monkeypatch.setattr(study.swarm, "checked", lambda *_: json.dumps(data).encode())
    catalog = [{"sample_id": "missing", "split_group": "night"}]
    result = study.texture_rows(None, catalog, {"night": 0})
    assert result["missing"] == {
        "gate": "missing",
        "score": None,
        "scored_seeds": 0,
        "prospective": True,
        "history": "missing_geometry",
    }
    data["features"]["missing"] = {"status": "missing", "persistence": None}
    with pytest.raises(ValueError, match="availability differs"):
        study.texture_rows(None, catalog, {"night": 0})

    for row, score in zip(data["rows"], (None, 0.2, 0.8), strict=True):
        row["gate"] = "ambiguous"
        row["scores"] = None if score is None else {"persistence": score}
        row["flagged"] = [] if score == 0.2 else ["persistence"]
    result = study.texture_rows(None, catalog, {"night": 0})
    assert result["missing"] == {
        "gate": "ambiguous",
        "score": 0.5,
        "scored_seeds": 2,
        "prospective": True,
        "history": "missing",
    }
