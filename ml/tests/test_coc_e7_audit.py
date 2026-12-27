import numpy as np
import pytest

from ml.eval.coc_e7_audit import (
    ARMS, CODES, changes, joint_codes, marginal, residual_agreement, stratified_joint,
)


def fixture_counts():
    truth = np.array([[0, 0, 1, 1], [2, 2, 255, 255]], dtype=np.uint8)
    decisions = np.array([
        [[0, 0, 2, 1], [0, 2, 88, 88]],  # original
        [[2, 0, 1, 1], [2, 2, 88, 88]],  # current
        [[2, 2, 1, 2], [2, 1, 88, 88]],  # temporal
        [[0, 2, 0, 1], [2, 0, 88, 88]],  # reflected
        [[0, 1, 2, 1], [1, 2, 88, 88]],  # average
    ], dtype=np.uint8)
    return truth, decisions


def test_joint_strata_reconcile_in_any_arm_order():
    truth, decisions = fixture_counts()
    codes, valid = joint_codes(truth, decisions)
    joint = stratified_joint(codes, np.indices(truth.shape)[0][valid], 2)
    assert joint.shape == (2, CODES)
    assert joint.sum(1).tolist() == [4, 2]
    for arm, prediction in zip(ARMS, decisions, strict=True):
        direct = np.bincount(3 * truth[valid] + prediction[valid], minlength=9).reshape(3, 3)
        assert np.array_equal(marginal(joint, arm).sum(0), direct)
    assert np.array_equal(marginal(joint, "temporal", "current"),
                          marginal(joint, "current", "temporal").swapaxes(-1, -2))
    with pytest.raises(ValueError, match="duplicate arm"):
        marginal(joint, "current", "current")
    with pytest.raises(ValueError, match="Invalid paired transition stratum"):
        stratified_joint(codes, np.full(len(codes), 2), 2)


def test_gain_loss_and_shared_temporal_change_are_separate():
    truth, decisions = fixture_counts()
    keys, _ = joint_codes(truth, decisions)
    joint = np.bincount(keys, minlength=CODES)
    assert changes(marginal(joint, "original", "temporal")) == {
        "recovered_tp_from_sky": 1,
        "recovered_tp_from_cloud": 0,
        "lost_tp_to_sky": 0,
        "lost_tp_to_cloud": 1,
        "new_sky_fp": 2,
        "new_cloud_fp": 1,
        "removed_sky_fp": 0,
        "removed_cloud_fp": 1,
    }
    assert residual_agreement(joint) == {
        "shared_additions_with_current": [1, 0, 1],
        "temporal_additions_without_current": [1, 1, 0],
        "temporal_only_additions_also_added_by_reflection": [1, 0, 0],
        "shared_removals_with_current": [0, 1, 0],
        "temporal_removals_without_current": [0, 0, 1],
        "temporal_only_removals_also_removed_by_reflection": [0, 0, 1],
    }


def test_joint_rejects_unknown_labeled_decision():
    truth, decisions = fixture_counts()
    decisions[0, 0, 0] = 255
    with pytest.raises(ValueError, match="Unknown class"):
        joint_codes(truth, decisions)


def test_entirely_unlabeled_frame_has_no_joint_observations():
    truth = np.full((2, 3), 255, dtype=np.uint8)
    decisions = np.full((len(ARMS), 2, 3), 255, dtype=np.uint8)
    keys, keep = joint_codes(truth, decisions)
    assert keys.size == 0
    assert not keep.any()
    assert not stratified_joint(keys, keys, 2).any()


def test_stability_stratum_keeps_appearance_axes_separate():
    import torch

    from ml.eval.coc_e7_audit import strata

    features = torch.zeros((21, 128, 128))
    features[16, :, :64] = .01
    features[16, :, 64:] = .03
    features[19, :64, :] = .60
    features[19, 64:, :] = .40
    valid = np.zeros((512, 512), dtype=np.bool_)
    valid[0, [0, 511]] = True
    valid[511, [0, 511]] = True
    zones = np.zeros_like(valid, dtype=np.uint8)
    logits = torch.zeros((3, 512, 512))
    binned = strata(zones, valid, features, logits, valid)
    assert binned["alignment_and_luma_change"].tolist() == [3, 2, 1, 0]
    assert binned["detail_alignment"].tolist() == [3, 3, 2, 2]
    assert binned["luma_change"].tolist() == [0, 1, 0, 1]
