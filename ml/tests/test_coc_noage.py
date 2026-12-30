"""Clock ablation, study identity and independent policy checks."""
from fractions import Fraction
import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_noage_joint as joint, coc_noage_replay as replay, coc_noage_score as score
from ml.train import coc_noage as study, coc_residual as residual, coc_temporal as temporal
from ml.train.coc_transfer_correction import Correction


def test_matched_training_rejects_absent_history_and_only_discards_elapsed_time():
    rng = torch.Generator().manual_seed(88)
    x = torch.randn((300, temporal.CHANNELS), generator=rng)
    x[:, -1] = torch.linspace(.01, 1., len(x))
    clean = study.without_clock(x)
    assert torch.equal(clean[:, :-1], x[:, :-1])
    assert not clean[:, -1].any() and x[:, -1].all()
    y = (x[:, temporal.CURRENT + 1] * 2).round().clamp(-1, 1).long() + 1
    counts = y.bincount().tolist()
    with pytest.raises(ValueError, match="expired"):
        study.matched_fit(clean, y, counts, 17)
    with pytest.raises(ValueError, match="21"):
        study.without_clock(x[:, :-1])
    heads, curves = study.matched_fit(x, y, counts, 17)
    clock, noage = heads["clock"], heads["noage"]
    assert len(curves["clock"]) == len(curves["noage"]) > 0
    assert torch.equal(clock.mean[:-1], noage.mean[:-1])
    assert not noage.layers[0].weight[:, -1].any()
    changed = x.clone()
    changed[:, -1] = .25
    assert torch.equal(noage(x), noage(changed))
    assert not torch.equal(clock(x), clock(changed))
    changed[:, temporal.CURRENT + 1] *= -1
    assert not torch.equal(noage(x), noage(changed))


def test_load_verifies_checkpoint_fold_origin_and_clock_weights(tmp_path):
    model = study.NoAge()
    model.layers[0].weight.data[:, -1].zero_()
    path = tmp_path / "heads.pt"
    torch.save({"noage": model.state_dict()}, path)
    meta = dict(seed=17, fold=1, plan=study.e8.PLAN_SHA, manifest=study.e8.MANIFEST_SHA,
                registered=study.frozen.REGISTERED, heads=sha256_file(path), sources=study.sources(),
                runtime_eligible=False, final_test_used=False)

    def write(**updates):
        (tmp_path / "receipt.json").write_text(json.dumps(dict(meta, **updates)))

    write()
    assert not study.load(tmp_path, 17, 1).training
    for key, wrong in (("heads", "wrong"), ("fold", 2), ("final_test_used", True),
                       ("runtime_eligible", True), ("sources", {})):
        write(**{key: wrong})
        with pytest.raises(ValueError, match="receipt"):
            study.load(tmp_path, 17, 1)
    model.layers[0].weight.data[:, -1].fill_(1)
    torch.save({"noage": model.state_dict()}, path)
    write(heads=sha256_file(path))
    with pytest.raises(ValueError, match="leakage"):
        study.load(tmp_path, 17, 1)


def test_replay_invariance_does_not_bypass_real_age_checks():
    x = torch.zeros(1, temporal.CHANNELS, 10, 10)
    ages = torch.tensor([336.])
    x[:, -1] = ages.item()/temporal.MAX_AGE
    heads = dict(current=residual.Head("current"), noage=study.NoAge(),
                 archived=residual.Head("temporal"), clock=residual.Head("temporal"))
    assert set(replay.predictions(x, ages, heads)) == set(replay.ARMS)
    for age in (0., -1., 10., temporal.MAX_AGE + 1., float("nan")):
        with pytest.raises(ValueError):
            replay.predictions(x, torch.tensor([age]), heads)
    heads["noage"] = lambda features: features[..., :3] + features[..., -1:]
    with pytest.raises(ValueError, match="elapsed"):
        replay.predictions(x, ages, heads)


def test_bounds_keep_common_truth_and_equal_episode_weighting():
    def item(group, clear, cloud):
        return dict(episode=group, counts=[clear, cloud, 0], support=10,
                    values=dict(a=Fraction(1, 4), b=Fraction(3, 4)))

    rows = [item("one", 10, 0), item("one", 10, 0), item("two", 0, 10)]
    result = score.compare(rows, "a", "b")
    assert (result["certain_wins"], result["certain_losses"]) == (2, 1)
    assert result["bootstrap"]["equal_group"]["estimate"] == [0., 0.]
    assert result["exposure_mean_pp"] == pytest.approx([-50/3, -50/3])
    assert score.compare([item("one", 0, 0)], "a", "b")["exposure_mean_pp"] == [-50., 50.]
    rows[0]["values"]["a"] = None
    assert score.compare(rows, "a", "b")["images"] == 2


def test_policy_counts_certainly_bad_obstructed_release():
    v = dict(cloud=1, visible=4)
    yes = dict(estimate=.25, abstain=[])
    no = dict(estimate=None, abstain=["review"])
    issued = score.combine([v]*3, [yes]*3)
    assert issued == Fraction(1, 4)
    assert score.combine([v]*3, [yes, no, yes]) is None
    with pytest.raises(ValueError):
        score.combine([v]*3, [yes, yes, dict(yes, estimate=.5)])
    row = dict(gate="high", support=10, counts=[2, 2, 4],
               reports=dict(archived=None, joint=issued))
    tally = score.policy([row], "joint")
    assert tally["added"] == tally["bad"] == tally["known_high_obstruction"] == 1
    assert tally["bad_count_delta"] == [1, 1]


def test_ensemble_withdrawals_keep_zero_estimates_and_count_each_image_once():
    lost = dict(reports=dict(noage=Fraction(0), joint=None),
                joint_vetoes=["history_disagreement", "low_margin"])
    held = dict(lost, reports=dict(noage=None, joint=None))
    assert score.withdrawals([lost, held]) == dict(
        images=1, reasons={"history_disagreement+low_margin": 1})
    with pytest.raises(ValueError, match="Missing veto"):
        score.withdrawals([dict(lost, joint_vetoes=[])])


def test_bounded_margin_does_not_set_obstruction_or_pair_route():
    before = torch.tensor([[[1., 1., 0.]], [[1.1, 1.8, 0.]], [[0., 0., 2.]]])
    head = Correction(((-1, 0), (0, 1), (1, 2)), (-.15, 0., 0.))
    changed = joint.adjusted_scores(before, head)
    assert (changed[1] > 0).tolist() == [[False, True, False]]
    assert before.argmax(0).tolist() == [[1, 1, 2]]
    ref = dict(history="missing", camera=None)
    assert joint.measure(before, changed, None, None, ref) == dict(bounded=None, joint=None)
    with pytest.raises(ValueError, match="route"):
        joint.measure(before, changed, changed, None, ref)


def test_combined_replay_rejects_counterfeit_history_and_changed_predictions():
    view = dict(cloud=2, current_cloud=2, visible=10, support=12, blocked=2, rgb_features=[0., .3, .2])
    ref = dict(history="missing", camera=view)
    row = dict(bounded=view, joint=view)
    score.check_joint(row, ref, None)
    altered = dict(row, joint=dict(view, cloud=5))
    with pytest.raises(ValueError, match="Unverified"):
        score.check_joint(altered, ref, None)
    verified = {"views": {"noage": dict(view, cloud=5, current_cloud=3)}}
    ref.update(history="paired")
    score.check_joint(altered, ref, verified)
    with pytest.raises(ValueError, match="temporal"):
        score.check_joint(row, ref, verified)
    with pytest.raises(ValueError, match="visibility"):
        score.check_joint(dict(row, joint=dict(view, visible=9)), ref, verified)


def test_joint_reuses_the_verified_batches_and_rejects_mismatched_ages(monkeypatch):
    names = ["a", "b", "c"]
    refs = {k: dict(history="paired", age=336) for k in ("a", "c")}
    refs["b"] = dict(history="unverified_core")
    calls = []

    def fake_batches(dataset, *unused):
        assert dataset == ["a", "c"]
        yield dict(sample_id=dataset), torch.zeros((2, 21, 4, 4)), torch.tensor([336., 336.]), None

    def predict(x):
        calls.append(x.shape)
        return x[..., :3]

    monkeypatch.setattr(joint.folds, "dataset", lambda _, subset: subset)
    monkeypatch.setattr(joint.temporal, "batches", fake_batches)
    args = (None, names, refs, None, None, None, predict)
    assert list(joint.paired_predictions(*args)) == ["a", "c"]
    assert calls == [(2, 4, 4, 21)]
    refs["a"]["age"] = 345
    with pytest.raises(ValueError, match="Predecessor age"):
        joint.paired_predictions(*args)
