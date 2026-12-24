"""Exercise the frozen E2 decisions and matched validation evidence."""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ml.coc import CLASS_NAMES, CONTRACT_VERSION
from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval.cloud_segmentation_metrics import confusion_metrics
from ml.eval.coc_e1 import RECORDS
from ml.eval.coc_e2 import (
    ARMS,
    CAMERA_ERAS,
    CONFIDENT_ERRORS,
    RECIPE,
    SAMPLING,
    SEEDS,
    TARGET_EPISODES,
    _human_exposure,
    _matched_runs,
    _pixel_exposure,
    _read_case,
    _summarize,
    _support,
)
from ml.models.cloud_classifier import CloudSegmenter

OTHER = "lenghu-episode:2020-01-15"
NO_CLOUD = "lenghu-episode:2022-01-20"
AFTER = "after_geometry_change"
BEFORE = "before_geometry_change"


def _report(*, improved=False, target_cloud_loss=0, other_cloud_loss=0,
            other_contamination_loss=False, target_has_contamination=True):
    contamination = [2, 1, 7] if improved else [6, 0, 4]
    elsewhere = [10, 0, 0] if other_contamination_loss else [6, 0, 4]
    target_counts = contamination if target_has_contamination else [0, 0, 0]
    target_errors = (1 if improved else 5) if target_has_contamination else 0
    rows = {
        TARGET_EPISODES[0]: ([[20, 0, 0], [target_cloud_loss, 20 - target_cloud_loss, 0], target_counts],
                             target_errors),
        TARGET_EPISODES[1]: ([[20, 0, 0], [0, 100, 0], contamination], 1 if improved else 5),
        OTHER: ([[20, 0, 0], [other_cloud_loss, 20 - other_cloud_loss, 0], elsewhere], 5),
        NO_CLOUD: ([[20, 0, 0], [0, 0, 0], elsewhere], 5),
    }

    def stratum(episodes, *, confidence=True):
        counts = np.array([rows[e][0] for e in episodes]).sum(axis=0)
        metrics = confusion_metrics(counts)
        metrics.update(image_count=len(episodes), images_with_labels=len(episodes),
                       total_pixel_count=1024 * len(episodes),
                       ignored_pixel_count=1024 * len(episodes) - metrics["labeled_pixel_count"])
        if confidence:
            metrics[CONFIDENT_ERRORS] = sum(rows[e][1] for e in episodes)
        return metrics

    return {
        "class_order": ["sky", "cloud", "contamination"],
        "ignore_index": 255, "confusion_orientation": "rows=truth, columns=prediction",
        "max_softmax_diagnostic_threshold": 0.8,
        "overall": stratum(list(rows)),
        "by_camera_era": {
            BEFORE: stratum([TARGET_EPISODES[0], TARGET_EPISODES[1]], confidence=False),
            AFTER: stratum([OTHER, NO_CLOUD], confidence=False),
        },
        "by_episode": {key: stratum([key]) for key in rows},
    }


def test_target_and_cloud_criteria_use_pooled_counts_with_per_seed_diagnostics():
    e1 = _report()
    wins = _report(improved=True, target_cloud_loss=2, other_cloud_loss=1)
    pooled = _summarize([[e1] * len(SEEDS), [wins, wins, e1]], pooled=True)
    assert pooled["criteria"]["outcome"] == "criteria_met"
    assert pooled["by_episode"][TARGET_EPISODES[0]]["cloud_guardrail"] == "regression"
    assert pooled["criteria"]["cloud_guardrails"]["by_episode"] == {OTHER: "within_limit", NO_CLOUD: "missing_support"}
    assert pooled["criteria"]["other_episodes_without_cloud_support"] == [NO_CLOUD]
    assert pooled["by_episode"][TARGET_EPISODES[0]]["e2_minus_e1"][CONFIDENT_ERRORS] == -8
    assert pooled["by_episode"][NO_CLOUD]["e2"]["cloud_recall"] is None
    assert len(pooled["pooled_miou_delta_paired_episode_95pct"]) == 2
    unchanged_seed = _summarize([[e1], [e1]], pooled=False)
    assert unchanged_seed["criteria"]["outcome"] == "criteria_not_met"


def test_five_point_limit_is_inclusive_and_applies_to_every_other_episode_and_era():
    e1 = _report()
    exactly_five_points = _report(improved=True, other_cloud_loss=1)
    summary = _summarize([[e1], [exactly_five_points]], pooled=False)
    assert summary["by_episode"][OTHER]["e2_minus_e1"]["cloud_recall"] == pytest.approx(-0.05)
    assert summary["criteria"]["outcome"] == "criteria_met"
    larger_loss = _report(improved=True, other_cloud_loss=2)
    summary = _summarize([[e1], [larger_loss]], pooled=False)
    assert summary["criteria"]["outcome"] == "criteria_not_met"
    assert summary["criteria"]["cloud_guardrails"]["by_episode"][OTHER] == "regression"
    assert summary["criteria"]["cloud_guardrails"]["by_camera_era"][AFTER] == "regression"


def test_each_target_requires_both_strict_improvements():
    e1 = _report()
    e2 = deepcopy(e1)
    target = TARGET_EPISODES[0]
    e2["by_episode"][target]["confusion_matrix"][2] = [5, 0, 5]
    summary = _summarize([[e1], [e2]], pooled=False)
    assert summary["criteria"]["target_episodes"][target] == {
        "status": "not_met", "higher_contamination_recall": True,
        "fewer_confident_contamination_to_sky_pixels": False,
    }
    assert summary["criteria"]["outcome"] == "criteria_not_met"


def test_target_gains_cannot_offset_an_overall_contamination_recall_regression():
    summary = _summarize([[_report()], [_report(improved=True, other_contamination_loss=True)]],
                         pooled=False)
    criteria = summary["criteria"]
    assert criteria["overall_contamination_recall"]["status"] == "not_met"
    assert criteria["overall_contamination_recall"]["e2_minus_e1"] == pytest.approx(-0.05)
    assert {row["status"] for row in criteria["target_episodes"].values()} == {"met"}
    assert criteria["outcome"] == "criteria_not_met"


@pytest.mark.parametrize("omit", [True, False])
def test_missing_preregistered_target_support_is_an_insufficient_result(omit):
    e1 = _report(target_has_contamination=False)
    e2 = _report(improved=True, target_has_contamination=False)
    if omit:
        for report in (e1, e2):
            del report["by_episode"][TARGET_EPISODES[0]]
    summary = _summarize([[e1], [e2]], pooled=False)
    assert summary["criteria"]["outcome"] == "insufficient_support"
    assert summary["criteria"]["target_episodes"][TARGET_EPISODES[0]] == {"status": "missing_support"}


@pytest.mark.parametrize("mutation, message", [
    (lambda report: report.update(max_softmax_diagnostic_threshold=0.9), "diagnostic threshold"),
    (lambda report: report["by_episode"][OTHER].update({CONFIDENT_ERRORS: 7}), "Invalid confident"),
    (lambda report: report["by_episode"][OTHER].update({CONFIDENT_ERRORS: 4}), "counts disagree"),
    (lambda report: report["by_episode"][OTHER]["per_class"]["cloud"].update(support=0), "support disagrees"),
])
def test_support_rejects_inconsistent_reports(mutation, message):
    report = _report()
    assert set(_support(report, diagnostics=True)["by_camera_era"]) == CAMERA_ERAS
    mutation(report)
    with pytest.raises(ValueError, match=message):
        _support(report, diagnostics=True)


def test_matched_runs_allow_only_output_seed_sampling_and_arm_supervision():
    runs = {
        (experiment, arm, seed): {
            "config": RECIPE | {"seed": seed, "output": f"{experiment}/{arm}-{seed}",
                                "human_sampling": sampling, "teacher_weight": 0.25 if arm == "teacher" else 0},
            "teacher": {"selected_ids_sha256": "fixed"} if arm == "teacher" else None,
            "dataset": {"records_sha256": "frozen", "manifest_sha256": "frozen"},
        }
        for experiment, sampling in SAMPLING.items() for arm in ARMS for seed in SEEDS
    }
    _matched_runs(runs)
    key = ("e2", "teacher", 19)
    for field in ("dataset", "teacher", "config"):
        modified = deepcopy(runs)
        modified[key][field]["unmatched"] = "different"
        with pytest.raises(ValueError, match="Unmatched"):
            _matched_runs(modified)


def test_exposure_replay_distinguishes_qualifying_groups_from_contaminated_images():
    groups = ["a", "a", "b"]
    pixels = np.array([[9, 0, 1], [10, 0, 0], [0, 10, 0]])
    rng = torch.Generator().manual_seed(17)
    visits = []
    expected = []
    for _ in range(2):
        draws = torch.multinomial(torch.tensor([2., 2., 1.], dtype=torch.double), 3,
                                 replacement=True, generator=rng).tolist()
        visits.append({k: sum(groups[i] == k for i in draws) for k in {groups[i] for i in draws}})
        expected.append(pixels[draws].sum(axis=0).tolist())
    audit = _pixel_exposure(groups, pixels, ["a"], {17: visits})
    assert audit["uniform_per_epoch"]["qualifying_episode_images"] == 2
    assert audit["uniform_per_epoch"]["contamination_labeled_images"] == 1
    assert audit["balanced_expected_class_pixels_per_epoch"] == pytest.approx([22.8, 6, 1.2])
    assert [row["class_pixels"] for row in audit["balanced_epochs_by_seed"][17]] == expected
    with pytest.raises(ValueError, match="differs from episode visits"):
        _pixel_exposure(groups, pixels, ["a"], {17: [visits[0], {"unknown": 3}]})
    with pytest.raises(ValueError, match="episode roster"):
        _pixel_exposure(groups, pixels, ["b"], {17: visits})


def test_balanced_draw_budget_and_no_validation_episode_visits():
    qualifying_episode = "lenghu-episode:2022-01-27"
    another_training_episode = "lenghu-episode:2020-04-22"
    run = {
        "training_images": 767, "config": {"human_sampling": SAMPLING["e2"]},
        "human_sampling": {"mode": SAMPLING["e2"], "training_draws_per_epoch": 767,
                           "contamination_bearing_episodes": [qualifying_episode]},
        "baseline": {"metrics": {"by_episode": {OTHER: {}}}},
    }
    history = [{"epoch": 1, "human_training_visits_by_episode": {
        qualifying_episode: 500, another_training_episode: 267,
    }}]
    exposure = _human_exposure(run, history)
    assert exposure["epochs"] == [{"epoch": 1, "draws": 767, "draws_from_qualifying_episodes": 500}]
    history[0]["human_training_visits_by_episode"][another_training_episode] -= 1
    with pytest.raises(ValueError, match="Unexpected human sampling visits"):
        _human_exposure(run, history)
    history[0]["human_training_visits_by_episode"][OTHER] = 1
    with pytest.raises(ValueError, match="Unexpected human sampling visits"):
        _human_exposure(run, history)


@pytest.mark.parametrize("artifact, message", [
    ("best.pt", "bound validation-only"), ("last.pt", "Final checkpoint digest mismatch"),
])
def test_artifact_reader_rejects_checkpoint_byte_changes(tmp_path, artifact, message):
    run = {
        "contract_version": CONTRACT_VERSION, "class_order": list(CLASS_NAMES), "task": "cloud_segmentation",
        "device": "cpu", "runtime_eligible": False, "final_test_used": False, "teacher": None,
        "config": RECIPE | {"seed": 17, "teacher_weight": 0.0},
        "dataset": {"records_sha256": RECORDS}, "baseline": {},
    }
    write_json(tmp_path / "run.json", run)
    run_sha = sha256_file(tmp_path / "run.json")
    state = {"contract_version": CONTRACT_VERSION, "class_order": list(CLASS_NAMES), "size": RECIPE["size"],
             "variant": RECIPE["variant"], "state_dict": CloudSegmenter(variant=RECIPE["variant"]).state_dict(),
             "run_sha256": run_sha, "epoch": RECIPE["epochs"]}
    for filename in ("best.pt", "last.pt"):
        torch.save(state, tmp_path / filename)
    write_json(tmp_path / "quality.json", {
        "contract_version": CONTRACT_VERSION, "status": "research_validation_only", "final_test_used": False,
        "runtime_eligible": False, "run_sha256": run_sha, "dataset": run["dataset"], "baseline": run["baseline"],
        "checkpoint_sha256": sha256_file(tmp_path / "best.pt"),
        "last_checkpoint_sha256": sha256_file(tmp_path / "last.pt"), "last_epoch": RECIPE["epochs"],
    })
    changed = tmp_path / artifact
    changed.write_bytes(changed.read_bytes() + b"extra trailing bytes")
    with pytest.raises(ValueError, match=message):
        _read_case(tmp_path, 17, False, "uniform")
