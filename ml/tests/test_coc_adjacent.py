"""Guard development membership, timeline breaks and conditional review claims."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pytest

from ml.eval import coc_adjacent as audit
from ml.eval import coc_decisive as baseline


def sample(n, counts, ratio):
    return {
        "support": n,
        "counts": counts,
        "cold_minus_registered_bad": [0, 1],
        "modes": {
            "cold_existing": {"predictions": {"q3_span100": {"ratio": ratio}}},
            "registered": {"predictions": {}},
        },
    }


def timeline():
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE members(source_id TEXT,kind TEXT);
        CREATE TABLE geometry(sample_id TEXT,mask_id TEXT);
        CREATE TABLE pairs(sample_id TEXT,split_group TEXT,training_eligible INTEGER,exclusion TEXT);
    """)
    names = [f"2020-01-11-19-{i:02d}-00" for i in range(15)]
    for name in names:
        db.execute("INSERT INTO members VALUES(?,'image')", (name,))
        db.execute("INSERT INTO geometry VALUES(?,'fixed')", (name,))
        db.execute("INSERT INTO pairs VALUES(?,'lenghu-filename-date:2020-01-11',1,NULL)", (name,))
    return db, names


@pytest.mark.parametrize(
    "change",
    [
        "UPDATE geometry SET mask_id='other' WHERE sample_id=?",
        "DELETE FROM geometry WHERE sample_id=?",
        "UPDATE pairs SET training_eligible=0 WHERE sample_id=?",
        "UPDATE pairs SET exclusion='reserved' WHERE sample_id=?",
        "UPDATE pairs SET split_group='another' WHERE sample_id=?",
        "INSERT INTO members VALUES(?||'_1','image')",
    ],
)
def test_window_does_not_skip_over_a_bad_neighbor(change):
    db, names = timeline()
    with closing(db):
        assert audit.window(db, names[7], "fixed") == names[1:14]
        with pytest.raises(ValueError, match="Incomplete"):
            audit.window(db, names[2], "fixed")
        db.execute(change, (names[6],))
        with pytest.raises(ValueError, match="Ineligible"):
            audit.window(db, names[7], "fixed")


def test_discontinuous_timeline():
    db, names = timeline()
    with closing(db):
        for table, column in [("members", "source_id"), ("geometry", "sample_id"), ("pairs", "sample_id")]:
            db.execute(
                f"UPDATE {table} SET {column}=replace({column},'-19-','-20-') WHERE {column}>?", (names[7],)
            )
        with pytest.raises(ValueError, match="discontinuity"):
            audit.window(db, names[7], "fixed")


@pytest.mark.parametrize(
    ("row", "visible", "label", "needed", "blocked"),
    [
        (sample(119232, [42974, 0, 0], (735, 3224)), 40489, "clear", 19268, 35770),
        (sample(119168, [0, 81379, 0], (7291, 7344)), 2039, "cloud", 7137, 35751),
        (sample(98240, [18300, 0, 21553], (323, 5641)), 50468, "clear", 34825, 7920),
    ],
)
def test_exact_one_sided_certificates(row, visible, label, needed, blocked):
    n = audit.needs(row)
    assert (n["more_visible"], n["class"], n["more_class"], n["more_blocked_to_fail"]) == (
        visible,
        label,
        needed,
        blocked,
    )
    added = [0, 0, 0]
    added[int(label == "cloud")] = needed
    assert baseline.assess(row, added, max(0, visible - needed))["delta"] == [0]
    added[int(label == "cloud")] -= 1
    assert baseline.assess(row, added, max(0, visible - needed + 1))["delta"] == [0, 1]
    assert baseline.assess(row, [0, 0, blocked])["delta"] == [1]
    assert baseline.assess(row, [0, 0, blocked - 1])["delta"] == [0, 1]


def test_perfect_one_class_overlap_cannot_release_a_report():
    active = np.ones(10, bool)
    truth = np.array([0] * 3 + [255] * 7, dtype=np.uint8)
    row = sample(10, [3, 0, 0], (0, 1))
    marks = np.zeros(10, dtype=np.uint8)
    vis = marks.copy()
    vis[4:] = 255
    r = audit.decision(row, active, truth, marks, vis)
    assert r["combined"]["delta"] == [0]
    assert r["intersection"]["delta"] == [0, 1]
    assert r["error_free_nonempty"] and not r["both_checked"]
    assert r["strict_delta"] == [0, 1]


def test_earlier_labels_are_a_separate_stress_test():
    active = np.ones(10, bool)
    truth = np.array([0, 2, 255, 255, 255, 255, 255, 255, 255, 255], dtype=np.uint8)
    row = sample(10, [1, 0, 1], (0, 1))
    copied = audit.copy_test(row, active, truth, np.zeros(10, dtype=np.uint8))
    assert copied["shared_errors"] == 1
    assert copied["added"] == [8, 0, 0]
    assert truth[1] == 2 and np.count_nonzero(truth == 255) == 8
    assert audit.bounds([[0], [0], [0, 1]]) == {"three": [0, 1], "all_bad_delta": [-15, 1]}


def test_reader_revision_and_task_are_bound(tmp_path):
    folder = tmp_path / "blind-sky"
    folder.mkdir()
    (folder / "protocol.txt").write_text("different")
    with pytest.raises(ValueError, match="Changed reader packet"):
        audit.observations(tmp_path, "sky", "pair")


def test_blind_sequence_packet_and_manual_revision(tmp_path):
    active = np.zeros((512, 512), bool)
    active[0, :10] = True
    truth = np.full_like(active, 255, dtype=np.uint8)
    truth[0, :3] = 0
    cohort, images = {}, {}
    for day in ("01", "02", "03"):
        ids = [f"2020-01-{day}-19-{i:02d}-00" for i in range(13)]
        cohort[ids[6]] = (sample(10, [3, 0, 0], (0, 1)), active, truth, b"survey")
        images[ids[6]] = {k: k.encode() for k in ids}
    out = tmp_path / "editor"
    args = SimpleNamespace(out=out, editor=True, manual=None)
    audit.editor(args, cohort, images)
    with pytest.raises(FileExistsError):
        audit.editor(args, cohort, images)
    data = (out / "data.js").read_text()
    context = (out / "packet.js").read_text()
    assert "2020-01-" not in data + context
    packet = json.loads(data.removeprefix("const PACKET = ").rstrip(";\n"))
    details = json.loads(context.removeprefix("const DETAILS = ").rstrip(";\n"))
    assert packet["blind"] and len(packet["items"]) == len(details) == 3
    assert details["001"]["sequence"] == list(range(-360, 361, 60))
    files = list((out / "prior").glob("*.jpg"))
    assert len(files) == 36 and all(p.read_text() not in cohort for p in files)
    item = packet["items"][0]
    assert item["allowed"] == [0, 10]
    marks = dict(
        audit.campaign.empty(),
        schema=audit.campaign.OPERATOR_SCHEMA,
        revision=packet["revision"],
        items=[{"id": item["id"], "key": item["key"], "runs": [[0, 10, 0]], "proposals": []}],
    )
    draft = tmp_path / "marks.json"
    draft.write_text(json.dumps(marks))
    args = SimpleNamespace(out=tmp_path / "out.json", editor=False, manual=draft)
    audit.editor(args, cohort, images)
    report = json.loads(args.out.read_bytes())
    assert report["conditional"]["three"] == [0, 2]
    assert sum(sum(r["added"]) for r in report["cases"].values()) == 7
    assert report["uses_future_context"] and not report["training_approved"]
    sequence = next(iter(images.values()))
    sequence[next(reversed(sequence))] = b"changed later exposure"
    with pytest.raises(ValueError, match="matching independent"):
        audit.editor(args, cohort, images)
