"""A producer mask partitions annotated evidence without changing the target."""
import sqlite3

import numpy as np
import pytest

pytest.importorskip("torch")

from ml.eval.coc_geometry_audit import (
    CONFIDENT, _reconcile, content_zones, map_geometry, region_counts,
)


def test_zones_keep_inner_boundary_and_use_diagonals():
    mask = np.ones((64, 64), dtype=np.uint8)
    mask[20, 30] = 0
    zones = content_zones(mask)
    assert zones.shape == (128, 128)
    assert np.all(zones[40:42, 60:62] == 0)
    assert zones[38, 58] == 1
    assert zones[36, 58] == 2
    assert zones[0, 100] == 1
    assert zones[100, 0] == 1
    assert zones[60, 40] == 2
    with pytest.raises(ValueError):
        content_zones(mask * 255)


def test_no_nearest_timestamp_geometry_fallback(tmp_path):
    np.savez(tmp_path / "geometry_masks.npz", first=np.ones((64, 64), dtype=np.uint8))
    con = sqlite3.connect(tmp_path / "pairs.sqlite3")
    con.execute("CREATE TABLE geometry (sample_id TEXT, mask_id TEXT)")
    con.execute("INSERT INTO geometry VALUES ('exact', 'first')")
    con.commit()
    con.close()
    rows = [{"split": "validation", "sample_id": "exact"}]
    ids, zones = map_geometry(rows, tmp_path)
    assert ids == ["first"] and zones.shape == (1, 128, 128)
    with pytest.raises(ValueError, match="Duplicate"):
        map_geometry(rows + rows, tmp_path)
    with pytest.raises(ValueError, match="Missing"):
        map_geometry([dict(rows[0], sample_id="other")], tmp_path)
    with pytest.raises(ValueError, match="Validation"):
        map_geometry([dict(rows[0], split="test")], tmp_path)


def test_partition_does_not_drop_errors_outside_mask():
    target = np.array([[[2, 2, 2], [0, 1, 255]]], np.uint8)
    pred = np.array([[[0, 0, 0], [1, 1, 0]]])
    conf = np.array([[[0.8, 0.799, 0.9], [1, 1, 1]]])
    zones = np.array([[[0, 1, 2], [0, 1, 2]]])
    counts, errors = region_counts(target, pred, conf, zones)
    assert errors.tolist() == [[1, 0, 1]]
    assert counts[0, :, 2, 0].tolist() == [1, 1, 1]
    assert counts.sum() == 5
    ep = {"confusion_matrix": [[0, 1, 0], [0, 1, 0], [3, 0, 0]], CONFIDENT: 2}
    ref = {"by_episode": {"one": ep}}
    rows = [{"split_group": "one"}]
    assert _reconcile(rows, ref, counts, errors) == {}
    ep[CONFIDENT] = 1
    assert _reconcile(rows, ref, counts, errors)["one"]["confident_delta"] == 1
    ep["confusion_matrix"][2][0] = 2
    with pytest.raises(ValueError, match="labels changed"):
        _reconcile(rows, ref, counts, errors)


def test_unknown_label_and_nonfinite_confidence_rejected():
    sample = np.ones((1, 4, 4), dtype=np.uint8)
    with pytest.raises(ValueError, match="Invalid"):
        region_counts(sample*3, sample, sample, sample)
    with pytest.raises(ValueError, match="Invalid"):
        region_counts(sample, sample, sample * np.nan, sample)


def test_assignment_digest_binds_mask_to_exact_frame(monkeypatch):
    import hashlib
    import json
    from ml.eval import coc_geometry_audit as audit

    cases = [{"sample_id": "first", "mask_id": "a"}, {"sample_id": "second", "mask_id": "b"}]
    expected = hashlib.sha256(json.dumps(cases, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    monkeypatch.setattr(audit, "ASSIGNMENTS", expected)
    assert audit.check_geometry(cases, audit.MASKS) == expected
    with pytest.raises(ValueError, match="geometry"):
        audit.check_geometry(cases, "altered")
    cases[0]["mask_id"], cases[1]["mask_id"] = "b", "a"
    with pytest.raises(ValueError, match="geometry"):
        audit.check_geometry(cases, audit.MASKS)
