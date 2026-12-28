"""Secondary controls on how far a public review can generalize."""
import json
from zipfile import ZipFile

import numpy as np
import pytest

from ml.eval import coc_campaign as c, coc_swarm as swarm, coc_swarm_view as view
from ml.eval.coc_swarm_transfer import (
    corroborate, fraction_effect, simple_rules, spatial_bins, summarize_pairs,
)


def test_nearest_uses_displayed_labels_only_and_abstains_without_evidence():
    pytest.importorskip("scipy.ndimage")
    visible = np.full((8, 12), c.UNKNOWN, np.uint8)
    a, b, d = simple_rules(visible)
    assert np.all(a == c.UNKNOWN) and np.all(b == c.UNKNOWN) and np.isinf(d).all()
    visible[0, 0], visible[4:6, 11] = 0, 2
    a, b, distance = simple_rules(visible)
    assert np.all(a == 2)
    assert b[0, 2] == 0 and b[4, 10] == 2
    assert distance[3, 4] == 5 and distance[4, 10] == 1
    assert (visible == c.UNKNOWN).sum() == visible.size-3
    with pytest.raises(ValueError):
        simple_rules(visible.astype(float))


def test_veto_never_adds_a_label_and_separates_visible_truth_from_unknown():
    truth = np.array([[0, 1, 2, 0], [255, 255, 255, 255]], np.uint8)
    a = np.array([[0, 0, 0, 2], [2, 1, 255, 1]], np.uint8)
    near = np.array([[0, 1, 1, 0], [0, 1, 1, 255]], np.uint8)
    checked, counts = corroborate(a, near, truth, truth < 3, truth == 255)
    assert checked.tolist() == [[0, 255, 255, 255], [255, 1, 255, 255]]
    assert counts == dict(control_conflicts=3, open_conflicts=1, reviewer_correct=0,
                          nearest_correct=2, neither_correct=1, no_anchor_open=1)
    with pytest.raises(ValueError):
        corroborate(a, near, truth, truth < 3, truth > 0)


def test_partial_fraction_and_episode_averaging():
    m = np.array([[20, 0, 0, 5], [3, 0, 0, 1], [0, 0, 4, 2]])
    a = fraction_effect(np.array([8, 2, 0]), m)
    assert a["cloud"]["no_fill"] == pytest.approx(100*(.2-6/39))
    assert a["cloud"]["update"] == pytest.approx(100*(2/33-6/39))
    assert a["obstruction"]["update"] == pytest.approx(100*(4/37-6/45))
    assert "cloud" not in fraction_effect(np.array([0, 0, 11]), m)
    assert fraction_effect(np.array([9, 2, 1]), np.zeros_like(m)) == {}
    sample = [("A",dict(no_fill=3, update=-2)), ("A",dict(no_fill=-3, update=2)),
              ("B",dict(no_fill=0, update=3))]
    result = summarize_pairs(sample)
    assert result["before_pp"] == 1.5 and result["after_pp"] == 2.5
    assert result["leave_one_out_delta_pp"] == [-1, 3]
    assert summarize_pairs([]) is None
    assert spatial_bins(np.array([0, 16.9, 17, 64, 128, np.inf]), np.ones(6, bool)) == [2, 1, 1, 2]


def test_history_orientation_is_a_display_check_only():
    rng = np.random.default_rng(810)
    current = rng.uniform(20, 70, (128, 128))
    rotated = current[::-1, ::-1].copy()
    check = view.rim_agreement(current, rotated)
    assert check["best"] == "rot180" and check["score"] == pytest.approx(1.)
    assert view.rim_agreement(current, current)["best"] == "identity"
    assert view.rim_agreement(current, np.ones_like(current))["best"] == "indeterminate"
    assert np.array_equal(rotated[::-1, ::-1], current)
    with pytest.raises(ValueError):
        view.rim_agreement(current, current[:120])


def test_bundled_suggestions_are_stable_and_exclude_photographs(tmp_path):
    for name in ["readme.txt","a.png","b.jpg","Q.csv","r.json"]:
        (tmp_path/name).write_text(name)
    view.bundle(tmp_path)
    path = tmp_path/"sky-review.zip"
    original = path.read_bytes()
    with ZipFile(path) as z:
        assert sorted(z.namelist()) == ["Q.csv", "r.json", "readme.txt"]
        assert z.testzip() is None
    path.unlink()
    view.bundle(tmp_path)
    assert original == path.read_bytes()


def test_array_masks_keep_omitted_pixels_and_no_pickle(tmp_path):
    records = {
        "b": dict(rank=2, proposals=dict(complete=[1, 1, 0], supported=[0, 1, 0], strict=[0, 0, 0])),
        "a": dict(rank=1, proposals=dict(complete=[0, 0, 2], supported=[0, 0, 2], strict=[0, 0, 2])),
    }
    base = {"a": [[511, 2, 2]]}
    drafts = dict(complete=dict(base, b=[[2, 1, 0], [3, 1, 1]]),
                  supported=dict(base, b=[[3, 1, 1]]), strict=base)
    path = tmp_path / "masks.npz"
    view.array_bundle(path, records, drafts)
    with np.load(path, allow_pickle=False) as values:
        assert values["public_id"].tolist() == ["a", "b"]
        assert values["rank"].tolist() == [1, 2]
        assert not values["training_approved"] and values["dev_only"]
        assert values["strict"].dtype == np.uint8
        assert values["supported"][0, 0, 511] == values["supported"][0, 1, 0] == 2
        assert values["complete"][1, 0, :5].tolist() == [255, 255, 0, 1, 255]
        assert (values["strict"][1] == 255).all()
    drafts["supported"]["b"] = [[3, 1, 1], [3, 1, 1]]
    with pytest.raises(ValueError, match="Invalid interval"):
        view.array_bundle(tmp_path / "bad.npz", records, drafts)


def test_archived_adjudicator_text_must_match_all_assignments(tmp_path):
    brief = tmp_path/"adjudicate.txt"
    brief.write_text("Decide each frame.\n\nReview these IDs.\n")
    packet = tmp_path/"packet"
    for d in range(3):
        task = packet/f"returns/0d{d}/assignment.txt"
        task.parent.mkdir(parents=True)
        task.write_text(brief.read_text() + f"00{d} 01{d}\n")
    assert view.confirm_brief(packet, 50) == brief
    task.write_text("A different instruction.\n002 012\n")
    with pytest.raises(ValueError, match="instructions"):
        view.confirm_brief(packet, 50)


def test_secondary_filter_only_exports_agreements_on_unmarked_pixels():
    pytest.importorskip("scipy.ndimage")
    truth = np.array([[0, 255, 255, 1, 1, 255]], dtype=np.uint8)
    exposed = np.array([[1, 0, 0, 0, 1, 0]], dtype=bool)
    withheld = (truth < 3) & ~exposed
    allowed = truth == c.UNKNOWN
    layers = {
        "complete": np.array([[0, 0, 2, 2, 0, 1]], np.uint8),
        "supported": np.array([[0, 0, 255, 255, 0, 255]], np.uint8),
    }
    evidence = {
        "rechecked": {"complete": [1, 1, 0], "supported": [1, 0, 0]},
        "matrix": {"matched_"+k: [[0]*4, [0, 0, 0, 1], [0]*4] for k in layers},
    }
    # Column two proposes obstruction, so either nearest class must veto it.
    output = view.agreement_layers(layers, truth, exposed, withheld, allowed, evidence)
    assert output == {"matched_complete": [[1, 1, 0], [5, 1, 1]], "matched_supported": [[1, 1, 0]]}
    assert layers["complete"].tolist() == [[0, 0, 2, 2, 0, 1]]
    evidence["rechecked"]["complete"][2] = 1
    with pytest.raises(ValueError, match="agreement filter"):
        view.agreement_layers(layers, truth, exposed, withheld, allowed, evidence)


def test_viewer_rejects_altered_marks_and_approval(tmp_path):
    marks = tmp_path/"drafts"
    marks.mkdir()
    checksums = {}
    for k in swarm.SCENARIOS:
        path = marks/f"{k}.json"
        c.save(path, c.empty())
        checksums[k] = c.digest(path.read_bytes())
    c.save(tmp_path/"records.json", {})
    summary = dict(**swarm.FLAGS, schema="public-sky-checks-v1", inputs=swarm.INPUTS, rules=swarm.RULES,
                   drafts=checksums, records=c.digest((tmp_path/"records.json").read_bytes()))
    entry = tmp_path/"summary.json"

    def verify():
        entry.write_text(json.dumps(summary))
        return view.verify_study(tmp_path, c.digest(entry.read_bytes()))

    assert verify()[0] == summary
    summary["training_approved"] = True
    with pytest.raises(ValueError):
        verify()
    summary["training_approved"] = False
    (marks/"strict.json").write_text("{}")
    with pytest.raises(ValueError):
        verify()
