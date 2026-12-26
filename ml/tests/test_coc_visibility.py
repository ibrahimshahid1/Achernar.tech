"""E6 must preserve joint label support and exclude hidden sky from supervision."""
import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ml.coc.checkpoint import load_checkpoint
from ml.eval import coc_native as native
from ml.eval import coc_visibility as audit
from ml.train import coc_visibility as experiment


def test_conditional_loss_is_weighted_joint_nll_with_no_hidden_state_target():
    raw = torch.tensor([[[[.1, .2, .3, -.1]], [[-.4, .5, .6, .7]], [[-.8, .9, -1., 1.1]]]],
                       dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([[[0, 1, 2, 255]]])
    weights = torch.tensor([.5, .75, 2.], dtype=torch.float64)
    joint = experiment.joint_log_probs(raw)
    torch.testing.assert_close(joint.exp().sum(1), torch.ones_like(labels, dtype=torch.float64))
    loss = experiment.masked_cross_entropy(joint, labels, weights)
    visibility = F.binary_cross_entropy_with_logits(raw[0, 2, 0, :3], raw.new_tensor([0., 0., 1.]), reduction="none")
    state = F.cross_entropy(raw[0, :2, 0, :2].T, torch.tensor([0, 1]), reduction="none")
    expected = (visibility @ weights + state @ weights[:2]) / weights.sum()
    torch.testing.assert_close(loss, expected)
    loss.backward()
    # The joint CE normalizes log probabilities a second time. Its zero
    # hidden-state derivative can carry a final floating-point rounding bit.
    assert raw.grad[:, :2, :, 2].abs().max() <= torch.finfo(raw.dtype).eps
    assert raw.grad[0, 2, 0, 2].item() < 0
    assert raw.grad[..., 3].count_nonzero() == 0


def test_extreme_logits_remain_finite_and_ignored_batch_has_zero_gradient():
    z = torch.tensor([10000., -10000., -9000.]).reshape(1, 3, 1, 1).requires_grad_()
    scores = experiment.joint_log_probs(z)
    assert torch.isfinite(scores).all()
    loss = experiment.masked_cross_entropy(scores, torch.tensor([[[255]]]))
    loss.backward()
    assert not loss.item() and z.grad.count_nonzero() == 0
    with pytest.raises(ValueError, match="BCHW"):
        experiment.joint_log_probs(z[:, :2])


def test_obstruction_is_scored_against_both_states_and_conditional_uses_truth():
    # The first pixel has a contamination plurality but P(visible)=.60.
    p = torch.tensor([[.29, .31, .40], [.11, .09, .80], [.05, .10, .85], [.7, .2, .1]])
    y = np.array([[1, 0, 2, 255]], dtype=np.uint8)
    z = p.T[:, None, :].log()
    extra = audit.decompose(z, y)
    np.testing.assert_array_equal(extra[:8], [1, 1, 0, 1, 1, 0, 0, 1])
    row = np.r_[native.image_counts(z, y, np.zeros_like(y, dtype=bool)), extra]
    m = audit.task_metrics(row)
    assert m["conditional_accuracy"] == 1
    assert m["false_obstruction_rate"] == .5
    assert m["obstruction_iou"] == .5
    row[12] += .001
    with pytest.raises(ValueError, match="losses"):
        audit.task_metrics(row)


@pytest.mark.parametrize("label", [2, 255])
def test_no_conditional_metrics_without_visible_support(label):
    y = np.full((3, 3), label, dtype=np.uint8)
    z = torch.zeros((3, 3, 3))
    row = np.r_[native.image_counts(z, y, np.zeros_like(y, dtype=bool)), audit.decompose(z, y)]
    m = audit.task_metrics(row)
    assert m["conditional_state_nll"] is None and m["conditional_accuracy"] is None
    assert (m["obstruction_nll"] is None) == (label == 255)


def test_paired_bootstrap_resamples_episodes_together():
    x = np.zeros((3, 4, native.FIELDS))
    x[:, :, 8] = 8
    x[:, :, 6] = 2
    y = x.copy()
    y[0, :, 8] += 1
    y[0, :, 6] -= 1
    result = audit.mean_seed_iou_change(x, y, draws=64)
    assert result["valid"] == 64
    np.testing.assert_allclose(result["paired_95"], [1/30, 1/30])


def test_trial_cannot_be_used_as_ordinary_coc_checkpoint_or_rebound(tmp_path):
    file = tmp_path / "research.pt"
    torch.save(dict(arm="factorized", seed=17, research_e6={}), file)
    with pytest.raises(ValueError, match="Unsupported"):
        load_checkpoint(file)
    (tmp_path / "trial.json").write_text(json.dumps({"arm": "joint"}))
    with pytest.raises(ValueError, match="provenance"):
        audit.load_trial(tmp_path, 17, "factorized", "hash")
