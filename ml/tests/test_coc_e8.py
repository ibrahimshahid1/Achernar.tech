"""E8 study invariants using only artificial features and labels."""
import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch

from ml.coc import IGNORE_INDEX
from ml.eval import coc_e8 as e8, coc_e8_summary as summary, coc_history_ablation as ablation
from ml.train import coc_folds as folds, coc_residual as res, coc_temporal as e7


def record(i, **kwargs):
    row = dict(sample_id=f"2024-01-{i:02d}-02-00-00", training_eligible=True, split="train",
               split_group=str(i), ancestor=str(i), rgb_sha256=str(i), camera_era="fixed",
               pixel_counts={"2": i % 2})
    return {**row, **kwargs}


def test_disjoint_balanced_whole_episodes_are_independent_of_record_order():
    rows = [record(i) for i in range(1, 21)]
    rows.append(record(21, split_group="5"))
    plan = folds.assign(rows)
    assert len(plan) == 20 and set(plan.values()) == set(range(5))
    assert plan == folds.assign(rows[::-1])
    assert np.ptp(np.bincount([plan[r["split_group"]] for r in rows])) <= 1


@pytest.mark.parametrize("kwargs", [{"training_eligible": False}, {"split": "validation"},
                                    {"sample_id": "2024-01-01-06-07-08"}, {"ancestor": "1"},
                                    {"rgb_sha256": "1"}, {"split_group": "1", "camera_era": "other"}])
def test_protects_reserved_rows_related_dates_and_camera_boundaries(kwargs):
    with pytest.raises(ValueError):
        folds.assign([record(1), record(2, **kwargs)])


def test_selection_same_as_e7_in_arbitrary_fold_order(monkeypatch):
    monkeypatch.setattr(e7, "SIZE", 24)
    names = ["a", "b", "c", "d"]
    chosen = res.selection(names)
    with pytest.raises(ValueError, match="Repeated"):
        res.selection(names+["d"])
    x = torch.arange(4*e7.CHANNELS*24*24).reshape(4, e7.CHANNELS, 24, 24).float()
    age = torch.tensor([0, 100, 1500, 200])
    mask = (torch.arange(4*24*24) % 4).reshape(4, 24, 24)
    mask[mask == 3] = IGNORE_INDEX

    def batch(ii):
        return dict(sample_id=[names[i] for i in ii], mask=mask[ii]), x[ii], age[ii], None

    monkeypatch.setattr(e7, "batches", lambda *_: [batch([0, 1, 2]), batch([3])])
    expected = e7.training_samples(None, None, None, None)
    bank = {}
    res.collect(bank, chosen, [batch([2, 0])])
    with pytest.raises(ValueError, match="Incomplete"):
        res.assemble(bank, chosen)
    with pytest.raises(ValueError, match="duplicate"):
        res.collect(bank, chosen, [batch([0])])
    res.collect(bank, chosen, [batch([1, 3])])
    assert not len(bank["a"][1])
    for a, b in zip(expected, res.assemble(bank, chosen), strict=True):
        assert torch.equal(a, b)
    age[1] += 1500
    stale = {}
    res.collect(stale, chosen, [batch([1])])
    assert not len(stale["b"][1])


@pytest.mark.parametrize("mode", ["current", "temporal"])
def test_weighted_reimplementation_matches_e7(monkeypatch, mode):
    monkeypatch.setattr(e7, "EPOCHS", 2)
    monkeypatch.setattr(e7, "BATCH", 20)
    x = torch.randn(150, e7.CHANNELS, generator=torch.Generator().manual_seed(42))
    y = torch.arange(len(x)) % 3
    old, losses = e7.fit_head(x, y, 18, temporal=mode == "temporal")
    head, curve = res.fit(x, y, e7.FIT_PIXELS[e7.SIZE], 18, mode, "weighted")
    assert curve == losses and torch.equal(head(x), old(x))
    equal, _ = res.fit(x, y, e7.FIT_PIXELS[e7.SIZE], 18, mode, "equal")
    assert not torch.equal(head(x), equal(x))


def test_perturbations_recompute_features_and_preserve_no_history():
    rng = torch.Generator().manual_seed(8)
    now, scores, past, ps = (torch.rand(4, 3, 16, 16, generator=rng) for _ in range(4))
    age = torch.tensor([1500., 1501., 0., -5.])
    x = e7.features(now, scores, past, ps, age)
    for control, a, b in (("reflected", past.flip(-1), ps.flip(-1)), ("duplicate", now, scores)):
        torch.testing.assert_close(res.history_control(x, age, control), e7.features(now, scores, a, b, age))
    moved = res.history_control(x, age, "shifted")
    assert torch.equal(moved[:, :e7.CURRENT], x[:, :e7.CURRENT])
    assert torch.equal(moved[:, e7.CURRENT:e7.CURRENT+3, :, 8:], ps[..., :-8])
    assert torch.equal(moved[:, e7.CURRENT:e7.CURRENT+3, :, 0], ps[..., 8])
    head = res.Head("temporal")
    with torch.no_grad():
        head.layers[-1].bias.fill_(2.)
    outputs = dict(res.predict(x, age, {"weighted_temporal": head}))
    for arm, predicted in outputs.items():
        assert torch.equal(predicted[1:], scores[1:])
        if arm != "original":
            assert torch.equal(predicted[0], scores[0]+2)


def test_channel_interventions_and_score_only_do_not_use_masked_values():
    x = torch.arange(1, e7.CHANNELS+1).float().reshape(1, 1, -1)
    assert res.Head("scores").normalize(x).nonzero().shape[0] == 3
    assert res.Head("current").normalize(x).nonzero().shape[0] == e7.CURRENT
    assert ablation.CF == e7.CHANNELS-2
    for key, count in (("without_correlation", 11), ("correlation_only", 1),
                       ("past_rgb_only", 3), ("past_scores_only", 3), ("changes_only", 6)):
        y = ablation.censor(x, key)
        assert torch.equal(y[..., :e7.CURRENT], x[..., :e7.CURRENT])
        assert y[..., e7.CURRENT:].count_nonzero() == count
        assert bool(y[..., ablation.CF]) == (key in ("correlation_only", "changes_only"))
    assert x.count_nonzero() == e7.CHANNELS


def test_sky_route_freezes_original_obstruction_at_each_native_pixel():
    truth = np.array([0, 1, 2, 2])
    original, _, fixed = e8.classify(torch.eye(3)[[0, 2, 1, 2]], truth)
    free, routed, kept = e8.classify(torch.eye(3)[[2, 0, 2, 0]], truth, fixed)
    assert kept.tolist() == [False, True, False, True]
    names = ["original", "new", "routed_new"]
    row = dict(age=12, counts=dict(zip(names, [original, free, routed], strict=True)))
    cm = summary.verify_counts(row, names)
    assert cm[2].tolist() == [1, 0, 0, 0, 0, 1, 1, 0, 1]
    with pytest.raises(ValueError, match="Cold"):
        summary.verify_counts({**row, "age": 0}, names)
    row["counts"]["routed_new"] = free
    with pytest.raises(ValueError, match="column"):
        summary.verify_counts(row, names)
    with pytest.raises(ValueError, match="Unpaired"):
        summary.verify_counts(row, names+["missing"])


def test_bootstrap_resamples_episodes_identically_and_preserves_undefined_scores():
    v = np.array([1, 0, 0, 1, 1, 0, 0, 0, 0])
    w = np.array([1, 0, 0, 0, 2, 0, 0, 0, 0])
    data = np.tile(np.stack([v, w]), (3, 4, 1, 1))
    r = summary.differences(data, ("a", "b"), [("b", "a")], 120)["b-minus-a"]
    assert r["cloud_iou"]["paired_95"] == [.5, .5]
    assert r["cloud_recall"]["by_seed"] == [.5]*3
    assert r["contamination_iou"]["valid_draws"] == 0
    assert r["contamination_iou"]["delta"] is None
    assert r["contamination_iou"]["paired_95"] is None


def test_source_receipt_allows_only_e7_terminal_newline():
    src = e8.sources()
    assert summary.source_matches(src)
    native = Path(e8.coc_native.__file__).read_bytes()
    src["coc_native.py"] = hashlib.sha256(native+b"\n").hexdigest()
    assert summary.source_matches(src)
    src["coc_native.py"] = hashlib.sha256(native+b"# edit\n").hexdigest()
    assert not summary.source_matches(src)


def test_validation_does_not_request_train_calibration_or_test_assets(monkeypatch):
    calls = []

    def inspect(root, *, verify_splits):
        calls.append((root, verify_splits))

    class Validation:
        def __init__(self, root, split, size):
            assert root == "fixture" and split == "validation" and size == 128
            self.records = [dict(split_group=i % 28, pixel_counts={
                str(c): n if i == 0 else 0 for c, n in enumerate(e8.coc_e5.NATIVE_PIXELS)})
                for i in range(150)]

        def __len__(self):
            return len(self.records)

    monkeypatch.setattr(e8, "inspect_human_dataset", inspect)
    monkeypatch.setattr(e8, "HumanCloudDataset", Validation)
    assert len(e8.validate_assets("fixture")) == 150
    assert calls == [("fixture", {"validation"})]
