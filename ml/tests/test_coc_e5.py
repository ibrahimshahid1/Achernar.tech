"""Generated fixtures for paired public scaling and native-grid evaluation."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ml.eval import coc_native as native
from ml.eval.coc_e5 import ARMS, NATIVE_PIXELS, SEEDS, TARGETS, cost, lowpass, summarize
from ml.models.cloud_classifier import CloudSegmenter
from ml.train.train_cloud_segmentation import initialize_model


@pytest.mark.parametrize("seed", [17, 18, 19])
def test_paired_width_preserves_initial_weights_and_reference_draws(seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        CloudSegmenter("tiny")
        reference = torch.randint(0, 4, (100,))
        torch.manual_seed(seed)
        wide = CloudSegmenter("small")
        torch.manual_seed(seed)
        paired = initialize_model("small", pair_tiny_augmentation=True)
        assert torch.equal(reference, torch.randint(0, 4, (100,)))
        for key, value in wide.state_dict().items():
            assert torch.equal(value, paired.state_dict()[key])


@pytest.mark.parametrize("variant,size,params,mac", [
    ("tiny", 128, 27499, 33431552),
    ("tiny", 192, 27499, 75220992),
    ("tiny", 224, 27499, 102384128),
    ("small", 128, 98259, 105660416),
])
def test_mac_cost(variant, size, params, mac):
    model = CloudSegmenter(variant).eval()
    assert cost(model, size) == {"conv_macs": mac, "parameters": params}
    assert not any(mod._forward_hooks for mod in model.modules())


def test_annotation_edge_includes_ignored_samples_and_image_boundary():
    mask = np.full((18, 17), 2, dtype=np.uint8)
    assert native.interior(mask).sum() == 10 * 9
    mask[4, 9] = 255
    mask[12, 12] = 1
    expected = np.zeros_like(mask, dtype=bool)
    for y in range(4, 14):
        for x in range(4, 13):
            expected[y, x] = (mask[y-4:y+5, x-4:x+5] == 2).all()
    np.testing.assert_array_equal(native.interior(mask), expected)


def test_projection_uses_pixel_centers_before_argmax():
    z = torch.zeros(1, 3, 1, 2)
    z[0, 0, 0, 0], z[0, 1, 0, 1] = 5., 1.
    bilinear = native.project(z, (1, 4), "bilinear")
    assert bilinear[0, 0].tolist() == [[5., 3.75, 1.25, 0.]]
    assert bilinear.argmax(1).tolist() == [[[0, 0, 0, 1]]]
    assert native.project(z, (1, 4), "nearest-exact").argmax(1).tolist() == [[[0, 0, 1, 1]]]
    with pytest.raises(ValueError):
        native.project(z, (1, 4), "bicubic")


def test_native_counts_and_denominators():
    mask = np.array([[0, 1, 255], [2, 2, 2]], dtype=np.uint8)
    inside = np.zeros_like(mask, dtype=bool)
    inside[1, 1:] = True
    z = torch.zeros(3, 2, 3)
    z[0, 0, 0] = z[1, 0, 1] = z[2, 0, 2] = 4
    z[0, 1, 0] = z[2, 1, 1] = z[1, 1, 2] = 4
    values = native.image_counts(z, mask, inside)
    summary = native.describe(values)
    assert summary["confusion"] == [[1, 0, 0], [0, 1, 0], [1, 1, 1]]
    assert summary["interior_predictions"] == [0, 1, 1]
    assert summary["confident_to_sky_count"] == 1
    m = summary["metrics"]
    assert m["contamination_iou"] == m["contamination_recall"] == 1/3
    assert m["contamination_precision"] == 1
    assert m["boundary_recall"] == 0 and m["interior_recall"] == .5
    assert m["nll"] == pytest.approx(np.log(1 + 2*np.exp(-4)) + 8/5)
    mask[0, 1] = 5
    with pytest.raises(ValueError):
        native.image_counts(z, mask, inside)


def test_no_support_is_not_perfect_or_zero_recall():
    mask = np.full((9, 9), 255, dtype=np.uint8)
    v = native.image_counts(torch.zeros(3, 9, 9), mask, native.interior(mask))
    assert not v.any()
    assert all(x is None for x in native.describe(v)["metrics"].values())
    paired = np.broadcast_to(v, (3, 2, native.FIELDS))
    report = native.compare(paired, paired, draws=10)
    assert not report["consistent_iou_gain"] and report["valid_draws"]["contamination_iou"] == 0
    json.dumps(report, allow_nan=False)


def test_paired_episodes_require_consistent_seed_effects_and_support():
    left = np.zeros((3, 4, native.FIELDS))
    left[:, :, (0, 4, 6, 8)] = [60, 50, 10, 10]
    right = left.copy()
    right[:, :, (6, 8)] = [4, 16]
    report = native.compare(left, right, draws=35)
    assert report["consistent_iou_gain"]
    assert report["paired_95"]["contamination_iou"] == pytest.approx([.3, .3])
    assert not native.compare(left[:, :1], right[:, :1])["paired_95"]
    right[2] = left[2]
    assert not native.compare(left, right, draws=35)["consistent_iou_gain"]
    right[:, 1, 6] += 1
    with pytest.raises(ValueError, match="support"):
        native.compare(left, right)
    with pytest.raises(ValueError, match="Incomplete"):
        summarize({})


def test_lowpass_changes_only_the_rgb_input():
    image = np.random.default_rng(43).integers(0, 256, (3, 128, 128), dtype=np.uint8).astype("f4") / 255
    original = image.copy()
    enlarged = lowpass(image, 192)
    assert enlarged.shape == (3, 192, 192)
    assert enlarged.dtype == np.float32 and 0 <= enlarged.min() <= enlarged.max() <= 1
    np.testing.assert_array_equal(image, original)
    np.testing.assert_array_equal(lowpass(image, 128), original)


def test_full_report_pairs_identical_native_support_and_rejects_reordered_episodes():
    episodes = dict(zip(TARGETS, ("before_geometry_change", "after_geometry_change"), strict=True))
    rows = np.zeros((2, native.FIELDS))
    support = np.asarray(NATIVE_PIXELS)
    rows[0, [0, 4, 8]] = support // 2
    rows[1, [0, 4, 8]] = support - support // 2
    rows[:, 11] = 5000
    trials = {}
    for arm, (variant, size) in ARMS.items():
        for seed in SEEDS:
            scores = {k: rows.tolist() for k in ("last", "selected", "nearest")}
            if size > 128:
                degraded = rows.copy()
                degraded[:, 6] += 1
                degraded[:, 8] -= 1
                scores["lowpass"] = degraded.tolist()
            trials[f"{arm}-{seed}"] = {
                "episodes": episodes, "arm": arm, "seed": seed, "variant": variant, "size": size,
                "scores": scores, "evaluation_source_sha256": {},
                "artifact": {"source_evidence": {"versions": {}, "computation_sha256": {}}},
            }
    output = summarize(trials)
    assert output["detail"]["tiny224"]["native_minus_lowpass"]["all"]["consistent_iou_gain"]
    assert not output["methods"]["last"]["contrasts"]["small128-minus-tiny192"]["all"]["consistent_iou_gain"]
    assert output["methods"]["last"]["arms"]["cosine"]["all"]["confusion"][2][2] == 3*NATIVE_PIXELS[2]
    assert not output["final_test_used"] and not output["runtime_eligible"]
    json.dumps(output, allow_nan=False)
    trials["small128-17"]["episodes"] = dict(reversed(list(episodes.items())))
    with pytest.raises(ValueError, match="episodes"):
        summarize(trials)
