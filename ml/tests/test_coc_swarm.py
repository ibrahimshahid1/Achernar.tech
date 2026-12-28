"""Small synthetic controls for the sealed public development review."""
from __future__ import annotations

import json
from itertools import product

import numpy as np
from PIL import Image, ImageFilter
import pytest

from ml.eval import (
    coc_anchored_inputs as anchors,
    coc_campaign as c,
    coc_swarm as swarm,
    coc_swarm_score as report,
)


def test_spatial_separation_and_shared_episode():
    for j in range(12):
        key = f"lenghu-episode:2020-01-{j+1:02d}"
        hidden, fit = anchors.partition(key)
        assert hidden.sum() == 256**2
        assert np.array_equal(hidden, anchors.partition(key)[0])
        # Measured along both axes, including diagonal contact.
        y, x = np.nonzero(hidden)
        assert not fit[max(0, min(y)-16):max(y)+17, max(0, min(x)-16):max(x)+17].any()
        assert fit.sum() == 512**2 - 272**2
    with pytest.raises(ValueError):
        anchors.partition("different-source")


def test_shard_membership_disjoint_and_complete():
    cohorts = dict(pilot=[f"{i:03}" for i in range(1, 51)],
                   additional=[f"{i:03}" for i in range(248, 50, -1)])
    ids = [swarm.shard(dict(cohorts=cohorts), k) for k in swarm.sealed_groups(248)]
    assert [len(x) for x in ids] == [50] + [33]*6
    assert [n for row in ids for n in row] == [f"{i:03}" for i in range(1, 249)]
    with pytest.raises(ValueError):
        swarm.sealed_groups(49)


def test_reject_duplicate_or_incomplete_records_and_tampered_bytes(tmp_path):
    (tmp_path / "assignment.txt").write_text("instructions\n001 002\n")
    path = tmp_path / "proposals.json"
    for value in ('{"001":{},"001":{},"002":{}}', '{"001":{}}', '{"001":{},"002":{},"003":{}}'):
        path.write_text(value)
        with pytest.raises(ValueError):
            swarm.read_batch(tmp_path, ["001", "002"])
    good = {"001": {}, "002": {}}
    path.write_text(json.dumps(good))
    assert swarm.read_batch(tmp_path, ["001", "002"]) == good
    with pytest.raises(ValueError):
        swarm.read_batch(tmp_path, ["002", "001"])
    old = c.digest(path.read_bytes())
    path.write_text("{}")
    with pytest.raises(ValueError):
        swarm.checked(path, old)


def test_override_preserves_certainty_and_does_not_mutate_other_readers():
    earlier = dict(base=2, sure=False, paint=[[1, True, "r", 10, 20, 100, 120]], note="Flank")
    adjudication = dict(base="a", sure=None, paint=[[0, False, "e", 50, 50, 20, 20]], note="Window")
    layer, sure = c.raster(swarm.resolve(adjudication, {"a": earlier}))
    assert (layer[0, 0], sure[0, 0]) == (2, False)
    assert (layer[21, 20], sure[21, 20]) == (1, True)
    assert (layer[50, 50], sure[50, 50]) == (0, False)
    assert len(earlier["paint"]) == len(adjudication["paint"]) == 1
    for invalid in (dict(base="d"), dict(sure=True), dict(paint=1)):
        with pytest.raises(ValueError):
            swarm.resolve(adjudication | invalid, {"a": earlier})


@pytest.mark.parametrize("shape", [(1, 1), (12, 9), (2, 43), (190, 145)])
def test_interior_matches_pil(shape):
    mask = np.random.default_rng(10).uniform(size=shape) > .017
    expected = Image.fromarray(mask.astype(np.uint8)).filter(ImageFilter.MinFilter(7))
    assert np.array_equal(swarm.interior(mask), np.asarray(expected).astype(bool))


def test_all_combinations_of_four_labels_and_confidence():
    # Make one uniform 7x7 block for every combination and inspect its center.
    cases = list(product(range(6), repeat=4))
    raw = np.asarray(cases, np.uint8).T
    field = np.tile(np.repeat(raw[:, None], 7, axis=2), (1, 7, 1))
    votes = swarm.adjudicate([(r % 3, r < 3) for r in field])
    assert set(votes) == set(swarm.SCENARIOS)
    assert all(v.dtype == np.uint8 for v in votes.values())
    for i, case in enumerate(cases):
        first = [v % 3 for v in case[:3]]
        sure = [v for v in case[:3] if v < 3]
        d = case[3] % 3
        majority = next((v for v in first if first.count(v) >= 2), first[2])
        decision = d if case[3] < 3 or len(set(first)) == 3 else majority
        supported = case[3] < 3 and len(sure) >= 2 and set(sure) == {d}
        strict = all(v == d for v in case)
        location = 3, 7*i+3
        assert votes["complete"][location] == decision
        assert votes["majority"][location] == majority
        assert votes["supported"][location] == (d if supported else c.UNKNOWN)
        assert votes["strict"][location] == (d if strict else c.UNKNOWN)
        assert votes["unanimous"][location] == (d if set(first) == {d} else c.UNKNOWN)


def test_pixels_abstain_across_transition_without_dropping_uncertain_case():
    base = np.zeros((20, 23), np.uint8)
    base[:, 10:] = 1
    sure = np.ones_like(base, bool)
    guesses = swarm.adjudicate([(base, sure)] * 4)
    assert (guesses["supported"][:, 7:13] == c.UNKNOWN).all()
    assert np.array_equal(guesses["complete"], base)
    assert (guesses["strict"][:, :7] == 0).all()
    assert (guesses["strict"][:, 13:] == 1).all()
    with pytest.raises(ValueError):
        swarm.adjudicate([(base, sure)] * 3)


def test_hidden_controls_count_unobserved_rows_and_shared_dates():
    a = np.zeros((3, 4), dtype=int)
    b, d = a.copy(), a.copy()
    a[1, 0] = 90
    b[2, 2] = 10
    d[2, 3] = 50
    totals = report.score_table([("one", a), ("one", b), ("two", b), ("three", d)])
    assert totals["accuracy"] == pytest.approx(20/110)
    assert totals["coverage"] == pytest.approx(110/160)
    assert totals["mean_episode_accuracy"] == pytest.approx(.55)
    assert totals["scored_episodes"] == 2 and totals["episodes"] == 3
    assert totals["scored_images"] == 3 and totals["images"] == 4
    assert totals["class_recall"][2] == pytest.approx(20/70)
    assert report.score_table([("three", d)])["mean_episode_accuracy"] is None


def test_ignored_pixels_stay_free_and_reports_do_not_change():
    rows = [dict(counts=[1, 1, 0], support=160, group="night", history="paired",
                 camera=[5, 5, 10], name="case", seed=s,
                 admit=["screen"], kept=["repeat_veto"]) for s in (17, 18, 19)]
    for changes, expected in (({}, "unknown"), ({"case": [79, 79, 0]}, "good"),
                              ({"case": [0, 0, 158]}, "bad")):
        outcomes = report.report_risk(rows, changes)
        for policy, count in (("guarded", 3), ("warnings", 3), ("median", 1)):
            status = outcomes["outcomes"][policy]
            assert status[expected] == status["issued"] == count
        assert outcomes["missed_by_all"] == int(expected == "bad")
    assert rows[0]["counts"] == [1, 1, 0]


def test_condition_for_extension_is_fixed():
    p = dict(complete=dict(free=[-3, -2], max_percent_per_image={"5": [-4, -1]},
                           failed_episodes={"1": [-5, 0]}))
    accuracy = dict(majority={"accuracy": .52}, supported={"accuracy": None})
    assert report.expand(p, accuracy, 2)["expand"]
    assert not report.expand(p, accuracy, 1)["expand"]
    assert not report.expand(p, accuracy | {"majority": {"accuracy": .5}}, 2)["expand"]
    p["complete"]["failed_episodes"]["1"] = [-5, -.1]
    assert not report.expand(p, accuracy, 2)["expand"]


def test_sealed_drawings_detect_late_edits_after_real_prepare(tmp_path, monkeypatch):
    packet = tmp_path / "packet"
    readers = packet / "readers"
    ids = [f"{i:03d}" for i in range(1, 51)]
    for sub in ("cards", "current", "previous", "anchors"):
        (readers / sub).mkdir(parents=True)
    (readers / "protocol.txt").write_text("Read only this batch")
    instructions = tmp_path / "adjudicate.txt"
    instructions.write_text("Check disagreements")
    index = {}
    for n in ids:
        index[n] = {}
        for sub, ext in (("cards", "png"), ("current", "png"), ("previous", "jpg"), ("anchors", "json")):
            raw = f"mock {n} {sub}".encode()
            (readers / sub / f"{n}.{ext}").write_bytes(raw)
            index[n][sub] = c.digest(raw)
    manifest = dict(archive=index, cohorts={"pilot": ids})
    monkeypatch.setattr(swarm, "journal", lambda _: manifest)
    for i, key in enumerate(swarm.READERS):
        home = packet / "returns" / f"0{key}"
        home.mkdir(parents=True)
        (home / "assignment.txt").write_text(" ".join(ids))
        c.save(home / "proposals.json", {n: dict(base=i, sure=True, paint=[], note=f"Reader {key} {n}")
                                         for n in ids})
    swarm.prepare(packet, 0, instructions)
    for i in range(3):
        home = packet / "returns" / f"0d{i}"
        (home / "votes").mkdir()
        assigned = ids[i::3]
        for n in assigned:
            (home / "votes" / f"{n}.png").write_bytes(b"votes")
        c.save(home / "proposals.json", {n: dict(base="b", sure=None, paint=[], note="Resolution "+n)
                                         for n in assigned})
    earlier = packet / "returns" / "0c" / "proposals.json"
    original = earlier.read_bytes()
    earlier.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="during arbitration"):
        swarm.collect(packet, 50)
    earlier.write_bytes(original)
    target = tmp_path / "sealed-50.json"
    swarm.seal(packet, 50, target)
    stamp = c.digest(target.read_bytes())
    assert len(swarm.reopen(packet, target, stamp)) == 50
    (packet / "returns" / "0d1" / "votes" / "002.png").write_bytes(b"revised")
    with pytest.raises(ValueError, match="after freeze"):
        swarm.reopen(packet, target, stamp)
    with pytest.raises(ValueError, match="Changed sealed"):
        swarm.reopen(packet, target, "0"*64)
