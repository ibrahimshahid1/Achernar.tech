"""Geometry and local evaluation contracts; fixtures do not measure sky accuracy."""
import json

import numpy as np
from PIL import Image
import pytest

from ml.coc.geometry import infer_views, make_plan, prepare_views, reconstruct_logits
from ml.coc.inference import preprocess_image
from ml.coc.transfer import coverage_reference, evaluate_local, view_summary, _check_modes


@pytest.mark.parametrize("width,height", [(12, 8), (8, 12), (8, 8), (25, 8), (1, 7)])
def test_tiles_are_square_cover_both_edges_and_preserve_every_source_pixel(width, height):
    plan = make_plan(width, height, 32, "tiles")
    seen = np.zeros((height, width), int)
    for view in plan["views"]:
        x0, y0, x1, y1 = view["crop"]
        assert x1 - x0 == y1 - y0
        seen[y0:y1, x0:x1] += 1
    assert seen.all()
    assert plan["views"][0]["crop"][:2] == [0, 0]
    assert plan["views"][-1]["crop"][2:] == [width, height]


def test_legacy_square_model_tensor_is_unchanged(tmp_path):
    rgb = np.random.default_rng(4).integers(0, 256, (8, 12, 3), dtype=np.uint8)
    path = tmp_path / "input.png"
    Image.fromarray(rgb).save(path)
    reference, _ = preprocess_image(path, 32)
    actual = prepare_views(rgb, make_plan(12, 8, 32, "square"))
    np.testing.assert_array_equal(actual, reference)


def test_letterbox_padding_never_becomes_sky_or_cloud_in_native_grid():
    plan = make_plan(12, 8, 12, "letterbox")
    views = prepare_views(np.full((8, 12, 3), 70, np.uint8), plan)
    assert np.all(views[:, :, :2] == 0) and np.all(views[:, :, 10:] == 0)
    logits = np.full((1, 3, 12, 12), -10, np.float32)
    logits[:, 2] = 100  # Arbitrarily confident padding contamination must vanish.
    logits[:, :, 2:10] = 0
    logits[:, 1, 2:10] = 3
    native = reconstruct_logits(logits, plan)
    summary, classes = view_summary(native, np.full((8, 12, 3), 70, np.uint8), None, "wide_field")
    assert np.all(classes == 1)
    assert summary["reason"] == "valid_region_required"


def test_overlapping_tiles_are_fused_before_argmax_and_pixel_count():
    plan = make_plan(6, 4, 4, "tiles")
    assert len(plan["views"]) == 2
    logits = np.zeros((2, 3, 4, 4), np.float32)
    logits[0, 0] = 4
    logits[1, 1] = 8
    native = reconstruct_logits(logits, plan)
    np.testing.assert_allclose(native[:, :, 2:4], np.array([2, 4, 0])[:, None, None] * np.ones((3, 4, 2)))
    rgb = np.arange(72, dtype=np.uint8).reshape(4, 6, 3)
    summary, _ = view_summary(native, rgb, np.ones((4, 6), bool), "wide_field")
    assert summary["valid_region_pixels"] == 24
    assert summary["cloud_fraction_of_classified_sky"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("domain,reason", [("unknown", "input_domain_required"), ("telescope", "telescope_view_unsupported")])
def test_unsupported_domains_withhold_coverage_even_with_an_explicit_roi(domain, reason):
    logits = np.zeros((3, 4, 6), np.float32)
    logits[1] = 2
    summary, _ = view_summary(logits, np.arange(72, dtype=np.uint8).reshape(4, 6, 3), np.ones((4, 6), bool), domain)
    assert summary["reason"] == reason and summary["cloud_fraction_of_classified_sky"] is None
    assert summary["local_target_domain_qualified"] is False


def test_complete_roi_required_for_precise_coverage_truth():
    mask = np.array([[0, 1, 255], [1, 2, 255]], np.uint8)
    assert coverage_reference(mask, np.ones((2, 3), bool))["available"] is False
    reference = coverage_reference(mask, mask != 255)
    assert reference["cloud_area_fraction_of_roi"] == .5
    assert reference["cloud_fraction_of_classified_sky"] == pytest.approx(2 / 3)


def test_adapted_checkpoint_cannot_silently_use_legacy_square():
    with pytest.raises(ValueError, match="recorded training geometry"):
        _check_modes(["square"], {"required_geometry": "coc-view-geometry-v1/tiles"})
    _check_modes(["tiles"], {"required_geometry": "coc-view-geometry-v1/tiles"})


def test_batched_view_inference_matches_single_view_calls():
    rgb = np.random.default_rng(3).integers(0, 256, (8, 24, 3), dtype=np.uint8)
    forward = lambda values: values * 2 - 1
    batched, _, _ = infer_views(rgb, 32, forward, "tiles", batch_size=3)
    single, _, _ = infer_views(rgb, 32, forward, "tiles", batch_size=1)
    np.testing.assert_array_equal(batched, single)


def test_geometry_tampering_and_nonfinite_outputs_fail():
    plan = make_plan(6, 4, 4, "tiles")
    plan["views"][0]["crop"][0] = 1
    with pytest.raises(ValueError, match="versioned transform"):
        prepare_views(np.zeros((4, 6, 3), np.uint8), plan)
    with pytest.raises(ValueError, match="finite logits"):
        reconstruct_logits(np.full((2, 3, 4, 4), np.nan), make_plan(6, 4, 4, "tiles"))


def test_evaluator_rejects_final_test_and_training_roles_before_loading(tmp_path):
    for role in ("test", "calibration", "train"):
        with pytest.raises(ValueError, match="development/validation"):
            evaluate_local(tmp_path, tmp_path / "output", roles=[role])
