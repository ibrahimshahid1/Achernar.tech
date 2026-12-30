"""Unit checks for the nested score banks, calibration fits and paired comparisons."""
from fractions import Fraction
import json

import numpy as np
import pytest
import torch

from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_calibration_metrics as metrics, coc_calibration_replay as replay
from ml.eval import coc_calibration_summary as summary
from ml.train import coc_calibration_bank as bank, coc_margin_calibration as cal


def test_calibration_roster_is_episode_disjoint_and_deterministic(monkeypatch):
    rows = [(str(i), (g, np.ones((2, 2)), np.array([0, 1])))
            for i, g in enumerate(["x", "x", "y", "z", "v", "y"])]
    halves = bank.half_assignment(rows)
    assert halves == bank.half_assignment(rows[::-1])
    with pytest.raises(ValueError, match="multiple episodes"):
        bank.half_assignment(rows[:2])
    seen = []

    def fit(items):
        seen.append([g for g, _, _ in items])
        head = bank.correction.Correction(((0, 0), (1, 1), (2, 2)), (.05*len(seen), 0, 0))
        return head, {}

    monkeypatch.setattr(bank.correction, "fit", fit)
    held, spec = bank.donor(rows)
    assert spec["halves"] == halves
    assert [name for name, *_ in held] == [name for name, _ in rows]
    for _, group, scores, _ in held:
        side = halves[group]
        assert group not in seen[side] and group in seen[1-side]
        np.testing.assert_allclose(scores, 1 + .05*(side+1))


def test_bank_rejects_changed_metadata_and_payload(tmp_path):
    path = tmp_path / "external.npz"
    info = bank.pack([("a", "episode", np.array([-1., 1.]), np.array([0, 1]))], path)
    meta = dict(role="external", seed=17, source=sha256_file(bank.__file__),
                plan=bank.e8.PLAN_SHA, split=bank.folds.SPLIT_SHA,
                transfer=bank.DEVELOPMENT[17], bank=info, **bank.transfer.FLAGS)
    training = [(dict(sample_id="a", split_group="episode"), 3)]
    record = tmp_path / "external.json"
    record.write_text(json.dumps(meta))
    x, y, groups, sizes, _ = cal.read_samples(tmp_path, 17, training, {})
    assert (x.tolist(), y.tolist(), groups, sizes) == ([-1., 1.], [0, 1], ["episode"], [2])
    with pytest.raises(ValueError, match="data source"):
        cal.read_samples(tmp_path, 18, training, {})
    with pytest.raises(ValueError, match="leaked"):
        cal.read_samples(tmp_path, 17, [(dict(sample_id="a", split_group="wrong"), 3)], {})
    path.write_bytes(path.read_bytes()+b"changed")
    with pytest.raises(ValueError, match="scores changed"):
        cal.read_samples(tmp_path, 17, training, {})


def test_equal_episode_image_pixel_weights_include_empty_images():
    w = cal.weights(["cold", "empty", "cold", "warm"], [2, 0, 1, 4])
    np.testing.assert_allclose(w, [.125, .125, .25, .125, .125, .125, .125])
    with pytest.raises(ValueError):
        cal.weights(["empty"], [0])


def test_temperature_and_affine_recover_identifiable_log_odds():
    # At scores -1 and +1 the cloud odds are 1:3 and 9:1 respectively.
    x = np.repeat([-1., 1.], [4, 10])
    y = np.array([1, 0, 0, 0] + [1]*9 + [0], dtype=np.uint8)
    w = cal.weights(["a", "b"], [4, 10])
    temp = cal.optimize(x, y, w, affine=False)
    affine = cal.optimize(x, y, w, affine=True)
    assert temp["intercept"] == 0 and temp["slope"] > 1
    assert affine["log_loss"] < temp["log_loss"] < temp["log_loss_before"]
    np.testing.assert_allclose(cal.apply(np.array([-1., 1.]), affine), np.log([1/3, 9]), atol=1e-6)
    with pytest.raises(ValueError, match="ranking"):
        cal.apply(x, dict(slope=-1, intercept=0))


@pytest.mark.parametrize("y", [[0, 0], [1, 0], [0, 1]])
def test_reject_one_class_reversed_or_separable_calibration(y):
    with pytest.raises(ValueError):
        cal.optimize(np.array([-1., 1.]), np.array(y), np.array([.5, .5]), affine=False)


def test_positive_affine_detects_separation_away_from_zero():
    for scores in ([1., 1., 2., 3.], [1., 2., 2., 4.], [1.]*4):
        with pytest.raises(ValueError, match="overlapping"):
            cal.optimize(np.array(scores), np.array([0, 0, 1, 1]), np.full(4, .25), affine=True)


def test_temperature_preserves_ties_and_labels():
    head = bank.correction.Correction(((0, 0), (1, 1), (2, 2)), (0, 0, 0))
    logits = torch.tensor([[2., -1., .1, 0.], [2., 0., -1., 1.], [0., -1., 0., 3.]])
    spec = dict(temperature=dict(slope=2., intercept=0.), affine=dict(slope=2., intercept=-.1))
    views = replay.calibrated_views(logits, logits, head, spec)
    assert views["temperature"][1].tolist() == pytest.approx([0., 2., -2.2, 2.])
    assert torch.equal(views["temperature"][2], logits[2])
    spec["temperature"]["intercept"] = .01
    with pytest.raises(ValueError, match="zero crossing"):
        replay.calibrated_views(logits, logits, head, spec)


def test_reliability_handles_saturation_and_margin_boundary():
    x = np.array([-1000., 0., replay.sky.MARGIN, 1000.])
    y = np.array([0, 1, 0, 1])
    stats = replay.reliability(x, y)
    assert stats["bins"][0] == [1, 0, 0, 0, 0, 1, 0, 1, 0, 1]
    assert (stats["confident"], stats["incorrect"], stats["confident_errors"]) == (3, 2, 1)
    assert metrics.describe(metrics.proportions(stats))["error_among_confident"] == pytest.approx(1/3)
    stats["bins"][0][0] += 1
    with pytest.raises(ValueError, match="bins"):
        metrics.proportions(stats)
    with pytest.raises(ValueError, match="finite"):
        replay.reliability(np.array([np.nan]), np.array([1]))


def test_aggregate_resamples_episodes_and_excludes_empty_support():
    def row(group, scores):
        stats = replay.reliability(np.array(scores), np.zeros(len(scores)))
        return dict(episode=group, members=[dict(arms={arm: dict(stats=stats) for arm in replay.ARMS})])

    result = metrics.aggregate([row("a", [-1]*20), row("a", [-1]), row("b", [1]), row("c", [])],
                               draws=50)
    assert (result["images"], result["episodes"], result["seed_pixels"]) == (3, 2, 22)
    assert result["equal_episode"]["bounded"]["incorrect"] == .5
    assert result["pooled"]["bounded"]["incorrect"] == pytest.approx(1/22)
    assert result["equal_episode_changes"]["temperature_minus_bounded"]["nll"]["paired_95"] == [0., 0.]


def test_matched_coverage_ranks_approved_only_and_respects_missing():
    def row(name, approved, baseline, quality):
        return dict(name=name, reports=dict(t=Fraction(0) if approved else None,
                                            b=Fraction(0) if baseline else None),
                    quality=dict(t=quality, b=quality), counts=[10, 0, 0], support=10, gate="low")

    rows = [row("b", True, False, .1), row("a", True, True, .1), row("c", False, False, 0)]
    match = summary.equal_coverage(rows, "t", "b")
    assert (match["per_arm"], match["shared"]) == (1, 1)
    assert match["candidate"]["good"] == 1
    assert summary.equal_coverage(rows[2:], "t", "b")["per_arm"] == 0
    assert rows[0]["reports"]["t"] == Fraction(0)
