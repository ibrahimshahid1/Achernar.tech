"""Exercise E3 schedule, paired comparisons and fixed selection policy."""
from copy import deepcopy
import math

import pytest

torch = pytest.importorskip("torch")

from ml.eval.coc_e3 import NLL, check_rates, choose_recipe, compare_checkpoints, _invariants


def _trace(schedule):
    parameter = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.AdamW([parameter], lr=0.001, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=576)
    history = []
    for _ in range(12):
        rates = []
        for _ in range(48):
            rates.append(optimizer.param_groups[0]["lr"])
            optimizer.step()
            if schedule == "cosine":
                scheduler.step()
        history.append({"learning_rates_by_update": rates, "learning_rate": rates[0],
                        "next_learning_rate": optimizer.param_groups[0]["lr"]})
    config = {"type": "AdamW", "schedule_unit": "optimizer_update", "learning_rate": 0.001,
              "weight_decay": 1e-2, "learning_rate_schedule": schedule, "updates_per_epoch": 48,
              "total_updates": 576}
    return config, history


@pytest.mark.parametrize("schedule", ["fixed", "cosine"])
def test_full_budget_agrees_with_torch(schedule):
    optimizer, history = _trace(schedule)
    check_rates(optimizer, history, schedule, 1e-2)
    if schedule == "cosine":
        assert history[0]["learning_rates_by_update"][1] < 0.001
        assert history[6]["learning_rate"] == pytest.approx(0.0005)
        assert history[-1]["learning_rates_by_update"][-1] > 0
        assert history[-1]["next_learning_rate"] == 0


def test_cosine_neither_epoch_stepped_nor_truncated():
    optimizer, history = _trace("cosine")
    history[0]["learning_rates_by_update"][1] = 0.001
    with pytest.raises(ValueError, match="at update 1"):
        check_rates(optimizer, history, "cosine", 1e-2)
    history[0]["learning_rates_by_update"].pop()
    with pytest.raises(ValueError, match="Incomplete"):
        check_rates(optimizer, history, "cosine", 1e-2)
    with pytest.raises(ValueError, match="budget"):
        check_rates(optimizer, history, "cosine", 1e-4)


def _report(nll, mistakes=1):
    def region(m):
        return {"confusion_matrix": [[6, 0, 0], [m, 5-m, 0], [1, 0, 2]],
                "confident_contamination_to_sky_pixels": 1}
    a, b = region(mistakes), region(1)
    total = {"confusion_matrix": [[12, 0, 0], [1+mistakes, 9-mistakes, 0], [2, 0, 4]],
             "confident_contamination_to_sky_pixels": 2}
    return {"overall": total, "by_episode": {"summer": a, "winter": b},
            "by_camera_era": {"before": a, "after": b}, NLL: nll}


@pytest.mark.parametrize("nll,mistakes,qualifies", [
    (0.39, 1, True), (0.39, 0, True), (0.4, 0, False), (0.39, 2, False), (0.41, 0, False)
])
def test_lower_nll_is_strict_and_equal_iou_qualifies(nll, mistakes, qualifies):
    result = compare_checkpoints([_report(0.4)]*3, [_report(nll, mistakes)]*3)
    assert result["criteria_met"] is qualifies
    assert result["delta"]["nll"] == pytest.approx(nll - 0.4)
    assert result["by_episode"]["winter"]["delta"]["mean_iou"] == 0
    assert result["miou_delta_paired_episode_95pct"][0] <= result["miou_delta_paired_episode_95pct"][1]


def test_selection_never_uses_best_epoch():
    def result(nll, miou, passed):
        return {"last": {"criteria_met": passed, "candidate": {"nll": nll, "mean_iou": miou}},
                "selected": {"criteria_met": True, "candidate": {"nll": 0.001, "mean_iou": 1}}}
    choices = {"cosine-1e-4": result(0.28, 0.49, False)}
    assert choose_recipe(choices) == "fixed"
    choices["cosine-1e-1"] = result(0.32, 0.52, True)
    choices["cosine-5e-2"] = result(0.32, 0.52, True)
    assert choose_recipe(choices) == "cosine-5e-2"
    choices["cosine-1e-2"] = result(0.33, 0.60, True)
    assert choose_recipe(choices) == "cosine-5e-2"
    choices["cosine-1e-1"] = result(0.32, 0.55, True)
    assert choose_recipe(choices) == "cosine-1e-1"


def test_missing_or_mismatched_evidence_rejected():
    group = [_report(0.3) for _ in range(3)]
    with pytest.raises(ValueError, match="seeds"):
        compare_checkpoints(group, group[:2])
    altered = deepcopy(group)
    altered[-1]["by_episode"]["winter"]["confusion_matrix"][0][0] += 1
    with pytest.raises(ValueError, match="support"):
        compare_checkpoints(group, altered)
    altered = deepcopy(group)
    altered[-1][NLL] = math.nan
    with pytest.raises(ValueError, match="loss"):
        compare_checkpoints(group, altered)


def test_matching_keeps_every_non_grid_config_and_source():
    a = {"config": {"output": "run1", "seed": 17, "weight_decay": 0.1,
                    "learning_rate_schedule": "cosine", "batch_size": 16},
         "source_sha256": {"ml/train/train_cloud_segmentation.py": "fixed"}}
    b = deepcopy(a)
    b["config"].update(output="run2", seed=19, weight_decay=1e-4, learning_rate_schedule="fixed")
    assert _invariants(a) == _invariants(b)
    b["config"]["batch_size"] = 20
    assert _invariants(a) != _invariants(b)
    b["config"]["batch_size"] = 16
    b["source_sha256"].clear()
    assert _invariants(a) != _invariants(b)


def test_replay_binds_both_endpoints_and_pools_stratified_loss():
    from ml.eval.coc_e3 import _attach_losses
    from ml.eval.coc_geometry_audit import ZONES

    def replay_report(loss):
        report = _report(loss)
        empty = {"confusion_matrix": [[0]*3]*3, "confident_contamination_to_sky_pixels": 0}
        images, cases = {}, []
        for ep, era in [("summer", "before"), ("winter", "after")]:
            cases.append({"sample_id": ep, "episode": ep, "adapter_era": era})
            images[ep] = {**dict.fromkeys(ZONES, empty), "interior": dict(report["by_episode"][ep]),
                          "nll_sum": loss * 14}
        checkpoint = {"epoch": 12, "sha256": "reference"}
        replay = {**checkpoint, "by_image": images, "episode_disagreements": {}, "nll": loss}
        assert _attach_losses(report, replay, cases, checkpoint) == pytest.approx(0.0)
        with pytest.raises(ValueError, match="NLL"):
            _attach_losses(dict(report, **{NLL: loss + 0.2}), replay, cases, checkpoint)
        with pytest.raises(ValueError, match="checkpoint"):
            _attach_losses(report, replay, cases, dict(checkpoint, sha256="unrelated"))
        images["summer"]["interior"] = empty
        with pytest.raises(ValueError, match="counts"):
            _attach_losses(report, replay, cases, checkpoint)
        return report

    result = compare_checkpoints([replay_report(0.5)] * 3, [replay_report(0.4)] * 3)
    assert result["by_episode"]["summer"]["delta"]["nll"] == pytest.approx(-0.1)
    assert result["by_camera_era"]["after"]["candidate"]["nll"] == pytest.approx(0.4)
    assert result["nll_delta_paired_episode_95pct"] == pytest.approx([-0.1, -0.1])


def test_paired_loss_interval_weights_pixels_in_sampled_episodes():
    import numpy as np
    from ml.eval.coc_e3 import _loss_interval
    # Five small episodes get worse and five large episodes improve by
    # 1 per pixel. The central 95% of draws contain 2 to 8 small episodes.
    def trial(a, b):
        return {"by_episode": {i: {"nll_sum": a if i < 5 else b} for i in range(10)}}

    matrices = np.zeros((2, 3, 10, 3, 3), dtype=int)
    matrices[:, :, :, 0, 0] = [10]*5 + [100]*5
    pair = [[trial(20, 200)]*3, [trial(30, 100)]*3]
    assert _loss_interval(pair, range(10), matrices) == pytest.approx([-780/820, -120/280])
