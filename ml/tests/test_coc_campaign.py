"""Tiny synthetic reader layers only. No survey files or live models required."""
import copy
import io
import json

import numpy as np
import pytest
from PIL import Image

from ml.eval import coc_campaign as c

N = c.SIZE


def panel():
    return {"base": 0, "sure": True, "note": "Fixture", "paint": [
        [2, False, "e", 80, 90, 18, 11],
        [1, True, "p", 6, 12, 100, 12, 100, 100],
        [0, True, "r", 45, 20, 70, 26],
    ]}


def test_regions_and_certainty():
    labels, sure = c.raster(panel())
    assert labels[14, 50] == 1 and sure[14, 50]
    assert labels[23, 50] == 0 and sure[23, 50]
    assert labels[95, 80] == 2 and not sure[95, 80]
    assert labels.dtype == np.uint8 and sure.dtype == bool


@pytest.mark.parametrize("paint", [
    [0, 1, "p", 1, 2, 3, 4, 5, 6], [True, True, "e", 2, 3, 4, 5],
    [3, True, "e", 4, 6, 8, 10], [0, False, "r", 0, 1, 512, 100],
    [0, True, "r", 2, 1, 1, 10], [1, True, "p", 2, 2, 3, 3],
    [1, True, "p", 2, 2, 3, 3, 4, 4, 5], [2, False, "e", 1, 2, 3, 0],
])
def test_invalid_paint(paint):
    with pytest.raises(ValueError):
        c.raster(dict(panel(), paint=[paint]))


def test_conservative_region_and_tie():
    readers = [c.raster(panel()) for _ in c.READERS]
    a, b, d = [x[0] for x in readers]
    a[333, 333], b[333, 333], d[333, 333] = 1, 0, 2
    a[310, 260] = b[310, 260] = 1
    d[300, 250] = 1
    layers = c.combine(readers)
    assert layers["majority"][333, 333] == 2
    assert layers["majority"][310, 260] == 1
    assert layers["majority"][300, 250] == 0
    assert layers["unanimous"][333, 333] == c.UNKNOWN
    assert layers["unanimous"][95, 80] == 2
    assert layers["consensus"][95, 80] == c.UNKNOWN
    assert layers["consensus"][300, 253] == c.UNKNOWN
    assert layers["consensus"][300, 254] == 0
    assert layers["consensus"][12, 60] == c.UNKNOWN
    assert layers["consensus"][35, 80] == 1


def fixture():
    item = dict(id="anon", key="frozen", allowed=[0, 2, 4, 3, N*N-1, 1], open=6)
    layer = np.zeros((N, N), np.uint8)
    layer[0, 4:7] = [1, 2, c.UNKNOWN]
    layer[-1, -1] = 1
    runs = c.encode(layer, c.allowed_mask(item))
    draft = c.empty()
    draft["items"].append(dict(id="anon", key="frozen", runs=runs))
    return draft, {"001": item}


def test_export_ignores_locked_and_unsure():
    draft, items = fixture()
    assert draft["items"][0]["runs"] == [[0, 2, 0], [4, 1, 1], [5, 1, 2], [N*N-1, 1, 1]]
    assert c.verify(draft, items) == {"anon": [2, 2, 1]}
    assert c.verify(c.empty(), items) == {}


def test_operator_export_does_not_count_proposals():
    draft, items = fixture()
    draft["schema"] = c.OPERATOR_SCHEMA
    item = draft["items"][0]
    item.update(runs=[[0, 1, 0]], proposals=[[1, 1, 2], [4, 1, 1]])
    assert c.verify(draft, items) == {"anon": [1, 0, 0]}
    item["runs"] = []
    assert c.verify(draft, items) == {}
    draft["items"].append(dict(item))
    with pytest.raises(ValueError, match="repeated"):
        c.verify(draft, items)
    draft["items"].pop()
    for proposal in ([[0, 2, 1]], [[2, 1, 2]], [[4, 1, 3]]):
        item.update(runs=[[0, 1, 0]], proposals=proposal)
        with pytest.raises(ValueError, match="locked, overlapping or invalid"):
            c.verify(draft, items)


def test_duplicate_votes_detected_under_different_format_and_notes(tmp_path):
    packet, work = tmp_path / "packet", tmp_path / "work"
    (packet / "source").mkdir(parents=True)
    (work / "raw").mkdir(parents=True)
    stream = io.BytesIO()
    Image.new("RGB", (N, N)).save(stream, "PNG")
    image = stream.getvalue()
    item = dict(id="anon", sha256=c.digest(image), allowed=[0, 6], open=6)
    item["key"] = c.digest(image+c.allowed_mask(item).tobytes())
    (packet / "source/anon.png").write_bytes(image)
    (work / "raw/001.png").write_bytes(image)
    for i, reader in enumerate(c.READERS):
        (work / reader).mkdir()
        (work / reader / "proposals.json").write_text(json.dumps({"001": dict(panel(), note=reader)}, indent=i))
    with pytest.raises(ValueError, match="Duplicated review votes"):
        c.proposals({"001": item}, packet, work)


@pytest.mark.parametrize("bad", [
    [[0, 3, 1]], [[0, 1, 1], [0, 1, 1]], [[4, 2, 0], [0, 2, 1]],
    [[0, 0, 0]], [[0, 1, False]], [[4, 1, 3]], [[N*N-1, 2, 1]], [],
])
def test_reject_edited_runs(bad):
    draft, items = fixture()
    draft["items"][0]["runs"] = bad
    with pytest.raises(ValueError):
        c.verify(draft, items)


def test_bad_identity_and_draft():
    draft, items = fixture()
    for key, value in (("revision", "other"), ("training_approved", True), ("draft", 1), ("dev_only", False)):
        with pytest.raises(ValueError):
            c.verify({**draft, key: value}, items)
    duplicate = copy.deepcopy(draft)
    duplicate["items"] *= 2
    with pytest.raises(ValueError):
        c.verify(duplicate, items)
    draft["items"][0]["key"] = "unverified"
    with pytest.raises(ValueError):
        c.verify(draft, items)
    with pytest.raises(ValueError):
        c.load_json('{"001":1,"001":2}')


def test_quality_distinguishes_open_and_error():
    ref = np.array([0, 1, 1, 2, 2, 255], np.uint8)
    predicted = np.array([0, 255, 0, 2, 2, 1], np.uint8)
    result = c.scores(c.agreement(ref, predicted, np.array([1, 1, 1, 1, 0, 1], bool)))
    assert result["coverage"] == .75 and result["accuracy"] == 2/3
    assert result["class_recall"] == [1., 0., 1.]
    assert result["class_precision"] == [.5, None, 1.]
    json.dumps(result, allow_nan=False)

    result = c.scores(np.array([[10, 0, 0, 0], [0, 10, 0, 0], [0, 0, 3, 97]]))
    assert result["class_recall"][2] == .03
    assert result["class_conditional_recall"][2] == 1.


def test_bounds_update_uses_same_truth_across_seeds():
    from ml.eval.coc_camera_bounds import interval_summary
    rows = [dict(name="A", seed=s, group="night", counts=[1, 1, 0], support=4, camera=(0, 3, 4))
            for s in (17, 18, 19)]
    base = interval_summary(rows)
    result = c.evaluate(rows, base, {"image": [0, 2, 0]}, [{"name": "A", "public_id": "image"}])
    assert result["free"] == pytest.approx([-75., -75.])
    assert result["width"] == 0
    assert result["reviewed"] == 1 and result["pixels"] == 2
    assert all(row["counts"] == [1, 1, 0] for row in rows)
