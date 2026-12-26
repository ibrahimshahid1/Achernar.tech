"""E7 must compare identical targets using strictly causal, correctly paired histories."""
import hashlib
import json
import sqlite3
from types import SimpleNamespace

from PIL import Image
import pytest
import torch

from ml.eval import coc_history, coc_temporal as audit, coc_temporal_gate as gate
from ml.train import coc_temporal as detector


PREV = "2020-03-21-19-00-00"
NOW = "2020-03-21-19-25-00"


def index(path, rows):
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE members(kind, source_id)")
    db.execute("CREATE TABLE geometry(sample_id, mask_id)")
    db.executemany("INSERT INTO members VALUES ('image', ?)", [(name,) for name, _ in rows])
    db.executemany("INSERT INTO geometry VALUES (?, ?)", rows)
    db.commit()
    return db


def test_immediate_image_only_with_positive_age_and_same_geometry(tmp_path):
    db = index(tmp_path/"db", [(PREV, "a"), (NOW, "a"), (NOW+"_1", "a"),
                               ("2020-03-21-19-25-01", "a")])
    db.execute("INSERT INTO members VALUES ('label', '2020-03-21-19-24-00')")
    assert detector.preceding(db, NOW) == (PREV, 1500, "a")
    assert detector.preceding(db, NOW+"_1") is None
    assert detector.preceding(db, "2020-03-21-19-25-01") == (NOW+"_1", 1, "a")
    assert detector.preceding(db, "2020-03-21-19-25-02") is None
    db.execute("INSERT INTO members VALUES ('image', '2020-03-21-19-22-00')")
    assert detector.preceding(db, NOW) is None
    db.execute("INSERT INTO geometry VALUES ('2020-03-21-19-22-00', 'b')")
    assert detector.preceding(db, NOW) is None
    db.close()


@pytest.mark.parametrize("previous,current", [
    (PREV, "2020-03-21-19-25-01"),
    ("2020-03-21-23-59-59", "2020-03-22-00-00-02"),
])
def test_excludes_overnight_and_stale_pairs(tmp_path, previous, current):
    db = index(tmp_path/"db", [(previous, "a"), (current, "a")])
    assert detector.preceding(db, current) is None
    db.close()


def test_manifest_validates_roles_across_multiday_episodes(tmp_path):
    other = "2020-03-22-19-25-00"
    path = tmp_path/"db"
    index(path, [(PREV, "a"), (NOW, "a"), (other, "a")]).close()
    rows = {NOW: dict(previous_id=PREV, seconds=1500, mask_id="a"), other: None}

    def check(fit, val, digest=None):
        data = json.dumps(rows).encode()
        (tmp_path/"manifest.json").write_bytes(data)
        return detector.check_history(tmp_path, path, SimpleNamespace(records=fit),
                                      SimpleNamespace(records=val), digest or hashlib.sha256(data).hexdigest())

    a = dict(sample_id=NOW, split_group="episode-1")
    b = dict(a, sample_id=other)
    assert check([a, b], []) == rows
    with pytest.raises(ValueError, match="cross-role"):
        check([a], [b])
    with pytest.raises(ValueError, match="cross-role"):
        check([a], [dict(b, split_group="episode-2", sample_id=PREV)])
    with pytest.raises(ValueError, match="roster"):
        check([a], [])
    with pytest.raises(ValueError, match="manifest"):
        check([a, b], [], "forged")
    rows[NOW]["previous_id"] = other
    with pytest.raises(ValueError, match="identity"):
        check([a, b], [])


def test_verify_native_previous_exposure(tmp_path):
    (tmp_path/"images").mkdir()
    path = tmp_path/"images"/(PREV+".jpg")
    row = dict(previous_id=PREV, sha256="")
    Image.new("RGB", (512, 512), (255, 0, 0)).save(path)
    with pytest.raises(ValueError, match="checksum"):
        detector.previous_rgb(tmp_path, row)
    row["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    x = detector.previous_rgb(tmp_path, row)
    assert x.shape == (3, 128, 128) and x[0].min() > .99 and x[1].max() < .01
    Image.new("RGB", (512, 511)).save(path)
    row["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="native"):
        detector.previous_rgb(tmp_path, row)


def test_rebuild_reads_only_indexed_history_bytes(tmp_path):
    db = index(tmp_path / "db", [(PREV, "a"), (NOW, "a")])
    for col in ("tar", "offset", "bytes"):
        db.execute("ALTER TABLE members ADD COLUMN " + col)
    db.execute("UPDATE members SET tar='test.tar', offset=2, bytes=3 WHERE source_id=?", (PREV,))
    (tmp_path / "test.tar").write_bytes(b"XXabcYY")
    cache = tmp_path / "cache"
    mirror = tmp_path / "mirror"
    cache.mkdir()
    mirror.mkdir()
    raw = coc_history.extract(db, tmp_path, [PREV, NOW], cache)
    assert json.loads(raw) == {PREV: None, NOW: dict(previous_id=PREV, seconds=1500, mask_id="a",
                                                     sha256=hashlib.sha256(b"abc").hexdigest())}
    assert raw == coc_history.extract(db, tmp_path, [PREV, NOW], mirror, cache / "images")
    assert (mirror / "images" / (PREV+".jpg")).read_bytes() == b"abc"
    db.close()


def test_controls_and_identity_fallback():
    current = torch.zeros(4, 3, 12, 12)
    earlier = torch.zeros_like(current)
    earlier[:, :, :, 0] = 1
    age = torch.tensor([300., 0., 1501., -1.])
    x = detector.features(current, current, earlier, earlier, age)
    wrong = detector.features(current, current, earlier.flip(-1), earlier.flip(-1), age)
    assert x.shape[1] == detector.CHANNELS and torch.isfinite(x).all()
    single, temporal = (detector.ResidualHead(mode) for mode in (False, True))
    with torch.no_grad():
        for head in (single, temporal):
            for param in head.parameters():
                param.zero_()
            head.layers[0].weight[0, detector.CURRENT] = 1.
            head.layers[-1].weight[0, 0] = 1.
    result = detector.predict(x, age, wrong, single, temporal)
    assert tuple(result) == audit.ARMS
    for arm in result.values():
        torch.testing.assert_close(arm[1:], current[1:])
    torch.testing.assert_close(result["current"], current)
    assert result["temporal"][0, 0, 0, 0] == 1
    assert result["reflected"][0, 0, 0, 0] == 0
    torch.testing.assert_close(result["reflected"], result["temporal"].flip(-1))
    torch.testing.assert_close(result["average"][0], .25*earlier[0])


def test_shared_fit_sampling_excludes_unpaired_and_ignored_pixels(monkeypatch):
    mask = (torch.arange(512) % 4).reshape(2, 16, 16)
    mask[mask == 3] = 255
    x = torch.zeros(2, detector.CHANNELS, 16, 16)
    x[1] = 1
    batch = ({"mask": mask}, x, torch.tensor([0., 300.]), None)
    monkeypatch.setattr(detector, "batches", lambda *args: [batch])
    pixels, labels = detector.training_samples(None, None, None, None)
    assert pixels.eq(1).all() and set(labels.tolist()) == {0, 1, 2}
    assert torch.equal(labels, detector.training_samples(None, None, None, None)[1])


def test_paired_comparison_requires_same_history():
    row = dict(name=NOW, group="ep", age=312, counts={k: [1]*14 for k in audit.ARMS})
    a = dict(frames=[row])
    with pytest.raises(ValueError, match="histories"):
        audit.paired_counts([a, dict(frames=[dict(row, age=313)])], lambda _: True)
    with pytest.raises(ValueError, match="histories"):
        audit.paired_counts([dict(frames=[row, row])], lambda _: True)


def test_routed_detector_preserves_obstructions_even_when_secondary_disagrees():
    base = torch.eye(3)[:, None, :]
    secondary = torch.tensor([[[0., 3., 4.]], [[2., 0., 0.]], [[5., 0., 0.]]])
    assert gate.route(base, secondary).tolist() == [[1, 0, 2]]
    with pytest.raises(ValueError, match="finite"):
        gate.route(base, secondary * float("nan"))
    with pytest.raises(ValueError, match="matching"):
        gate.route(base, secondary[:, :, :2])


def test_routed_comparison_fails_if_any_obstruction_count_changes():
    cm = torch.eye(3, dtype=torch.int64).tolist()
    sample = dict(name=NOW, group="ep", confusion=dict(original=cm, current=cm, temporal=cm))
    paired = gate.compare([[sample]])
    assert paired["cloud_iou"]["vs_original"]["paired_95"] == [0., 0.]
    sample["confusion"]["temporal"] = [[0, 0, 1], [0, 1, 0], [0, 0, 1]]
    with pytest.raises(ValueError, match="obstruction"):
        gate.compare([[sample]])
