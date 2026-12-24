"""Public E4 contract tests on generated data only."""
import json
import math

import numpy as np
import pytest

pytest.importorskip("torch")

from ml.coc.calibration_split import calibration_split, partition
from ml.eval.coc_e4 import _reconcile, summarize_arm, summarize_pair
from ml.eval.coc_temperature import (
    BINS, BOUNDS, episode_statistics, fit_temperature, paired_change,
    reliability, risk_coverage, score_pixels,
)


def _training_rows():
    return [dict(sample_id=f"{i}-{j}", split="train", training_eligible=True,
                 split_group=f"g{i}", ancestor=f"a{i}-{j}", rgb_sha256=f"rgb{i}-{j}",
                 camera_era="before" if i < 25 else "after", pixel_counts={"2": j})
            for i in range(50) for j in range(2)]


def test_split_is_whole_episode_stratified_and_permutation_independent():
    rows = _training_rows()
    parts = partition(rows)
    assert parts == partition(rows[::-1])
    assert set(parts["fit"]).isdisjoint(parts["calibration"])
    assert len(parts["fit"]) + len(parts["calibration"]) == 50
    # 0.18 * 25 rounds to four per era.
    assert sum(int(g[1:]) < 25 for g in parts["calibration"]) == 4
    assert sum(int(g[1:]) >= 25 for g in parts["calibration"]) == 4
    with pytest.raises(ValueError, match="eligible"):
        partition(rows + [dict(rows[0], split="validation")])
    with pytest.raises(ValueError, match="eras"):
        partition([dict(rows[0], camera_era="other")] + rows[1:])


@pytest.mark.parametrize("field", ["ancestor", "sample_id", "rgb_sha256"])
def test_split_rejects_leakage_even_between_original_training_groups(tmp_path, field):
    rows = _training_rows()
    split = partition(rows)
    a, b = [next(row for row in rows if row["split_group"] in split[k]) for k in ("fit", "calibration")]
    b[field] = a[field]
    (tmp_path / "records.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    with pytest.raises(ValueError, match=field):
        calibration_split(tmp_path)


def test_known_temperature_and_shift_invariance():
    # The class proportions are (0.8, 0.1, 0.1) so exp(gap/T) must equal 8.
    x = np.tile([2 * math.log(8), 0, 0], (10, 1))
    y = np.array([0]*8 + [1, 2])
    fit = fit_temperature(x, y)
    assert fit["temperature"] == pytest.approx(2.0, abs=1e-10)
    assert fit["nll_after"] < fit["nll_before"]
    assert fit_temperature(x + 8000, y)["temperature"] == pytest.approx(2.0)
    assert fit_temperature(x*0, y)["temperature"] == 1.0
    raw, scaled = (score_pixels(x, y, t) for t in (1, 2))
    np.testing.assert_array_equal(raw[1], scaled[1])
    stats = episode_statistics(scaled, np.zeros(10, dtype=int), 1)
    reliability_row = reliability(stats[0])
    assert reliability_row["ece"] == pytest.approx(0, abs=1e-14)
    assert reliability_row["brier"] == pytest.approx(0.34)
    assert reliability_row["correct"] == 8


@pytest.mark.parametrize("target,expected", [(0, BOUNDS[0]), (2, BOUNDS[1])])
def test_boundary_solution_reported(target, expected):
    result = fit_temperature(np.array([[1., 0., 0.]]), np.array([target]))
    assert result["at_bound"] and result["temperature"] == expected


@pytest.mark.parametrize("x,y", [([[0., 1., 2.]], [255]), ([[0., 1., np.nan]], [0]),
                                 (np.empty((0, 3)), []), ([[1., 2.]], [1]), ([[1., 0., 0.]], [0.5])])
def test_bad_logits_and_ignore_labels_cannot_enter_fitting_or_scoring(x, y):
    with pytest.raises(ValueError):
        fit_temperature(x, y)
    with pytest.raises(ValueError):
        score_pixels(x, y, 1)


def test_exact_bin_edges_ties_and_danger_count():
    conf = np.array([1, .8, .8, .4, .4])
    correct = np.array([True, False, True, False, True])
    missed = np.array([False, True, False, True, False])
    scores = (conf, correct, 1-conf, 1-conf, missed)
    stats = episode_statistics(scores, np.zeros(len(conf), dtype=int), 1)
    row = reliability(stats[0])
    assert len(row["bins"]) == BINS
    assert [row["bins"][b]["count"] for b in (6, 12, 14)] == [2, 2, 1]
    assert row["confident_contamination_to_sky"] == 1
    curve = risk_coverage(scores)
    assert set(r["retained"] for r in curve["points"]) == {1, 3, 5}
    assert curve["points"][-1]["risk"] == pytest.approx(.4)
    assert curve["area"] == pytest.approx((2/3 + 2*.4)/5)


def _example(conf, hit):
    scores = (np.array(conf), np.array(hit), np.ones(len(conf)), np.zeros(len(conf)),
              np.zeros(len(conf), dtype=bool))
    return episode_statistics(scores, np.arange(len(conf)), len(conf))


def test_bootstrap_resamples_whole_episodes_and_pairs_both_sides():
    before = np.stack([_example([.75, .75], [True, False])]*3)
    after = np.stack([_example([.50, .50], [True, False])]*3)
    assert paired_change(before, before)["ece"] == [0., 0.]
    assert paired_change(before, after)["ece"] == pytest.approx([-.25, .25])
    assert paired_change(before[:, :1], after[:, :1]) is None
    broken = after.copy()
    broken[0, 0, 0] = 1
    with pytest.raises(ValueError, match="support"):
        paired_change(before, broken)


def test_stratum_guard_and_no_cancellation_across_models():
    estimates = np.stack([_example([.50, .50], [hit, hit]) for hit in (True, False)])
    result = summarize_pair(estimates, estimates)
    assert result["stacked_before"]["ece"] == 0
    assert result["before"]["ece"] == .5
    a = np.stack([_example([.75, .75], [True, True])]*3)
    b = np.stack([_example([.95, .95], [True, True])]*3)
    report = summarize_arm({"all": (a, b), "problem": (b, a)}, ["a", "b"])
    assert report["strata"]["all"]["ece_not_increased"]
    assert not report["meets_ece_rule"] and report["failed_strata"] == ["problem"]
    assert not summarize_pair(a*0, b*0)["ece_not_increased"]


def test_replay_must_match_both_saved_endpoints():
    x, y = np.eye(3), np.arange(3)
    scores = score_pixels(x, y, 1)
    ref = {"unweighted_partial_cross_entropy": scores[2].mean(),
           "by_episode": {"a": {"confusion_matrix": np.eye(3, dtype=int).tolist()}}}
    args = x, y, np.zeros(3, dtype=int), {"episodes": ["a"]}, scores
    assert _reconcile(*args, ref) == np.eye(3).tolist()
    with pytest.raises(ValueError, match="replay"):
        _reconcile(*args, dict(ref, unweighted_partial_cross_entropy=0))
    ref["by_episode"]["a"]["confusion_matrix"][0][0] = 2
    with pytest.raises(ValueError, match="replay"):
        _reconcile(*args, ref)
