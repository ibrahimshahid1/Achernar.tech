"""The offline probe changes age only and never falls back to older history."""
import pytest
import torch

from ml.eval import coc_trex_replay as replay, coc_trex_timing as timing
from ml.train.coc_temporal import CHANNELS, MAX_AGE, ResidualHead


def test_fit_support_counts_distinct_episodes_and_excludes_query():
    support = [(6, "early"), (97, "short"), (334, "a"),
               (336, "a"), (338, "b"), (1202, "c"), (1206, "d")]
    assert timing.supported_episodes(3, support, 3) == 1
    assert timing.supported_episodes(336, support, 3) == 2
    assert timing.supported_episodes(336, support, 3, excluded="a") == 1
    assert timing.supported_episodes(1204, support, 3) == 2
    assert timing.supported_episodes(1220, support, 3) == 0
    assert timing.supported_episodes(1220, support, 15) == 1
    for age in (0, -1, float("nan"), MAX_AGE + 1):
        assert timing.supported_episodes(age, support, 3) == 0


def test_development_retention_explicitly_excludes_the_query_episode():
    registered = {"first": (334, "a", "paired"), "second": (336, "a", "paired"),
                  "third": (338, "b", "paired"), "fourth": (340, "c", "near_duplicate"),
                  "fifth": (0, "c", "missing")}
    support = [(age, group) for age, group, _ in registered.values() if age]
    counts = timing.summarize_development(registered, support)
    assert counts["within_3_seconds_excluding_query_episode"] == {
        "supported_predecessors": 1, "supported_verified_pairs": 1}
    assert counts["within_15_seconds_excluding_query_episode"] == {
        "supported_predecessors": 4, "supported_verified_pairs": 3}


def test_walk_uses_only_immediate_same_camera_slot():
    def frame(name, camera, minute, second, previous, sequence):
        return dict(id=name, camera=camera, utc=f"2024-01-01T06:{minute:02}:{second:02}.1Z",
                    previous_id=previous, sequence=sequence)

    samples = [frame("a", "cam-a", 0, 54, None, "a"),
               frame("b", "cam-a", 0, 57, "a", "a"),
               frame("x", "cam-b", 1, 0, None, "x"),
               frame("c", "cam-a", 1, 0, "b", "a"),
               frame("d", "cam-a", 1, 6, None, "d"),
               frame("e", "cam-a", 1, 9, "d", "d"),
               frame("f", "cam-a", 20, 54, None, "f")]
    plans = replay.schedule(samples)
    assert plans["immediate"] == {"a": None, "b": "a", "x": None, "c": "b",
                                  "d": None, "e": "d", "f": None}
    assert plans["lag1200_probe"] == {"f": "a"}
    assert timing.route(plans["immediate"]["f"], "paired", 99) == "missing_contiguous_slot"
    assert timing.route(plans["immediate"]["d"], "paired", 99) == "missing_contiguous_slot"
    assert timing.route(plans["immediate"]["e"], "near_duplicate", 99) == "near_duplicate"
    assert timing.route(plans["immediate"]["e"], "paired", 1) == "underrepresented_age"
    assert timing.route(plans["immediate"]["e"], "paired", 2) == "paired"
    samples[-1]["previous_id"] = "a"
    with pytest.raises(ValueError, match="predecessor"):
        replay.schedule(samples)


@torch.inference_mode()
def test_age_only_sweep_matches_direct_forward_and_detects_relu_changes():
    head = ResidualHead(temporal=True).eval()
    head.mean[-1] = 0.25
    head.scale[-1] = 0.1
    first, _, last = head.layers
    first.weight.zero_()
    first.bias.zero_()
    first.weight[0, -1] = 1
    last.weight[1, 0] = 1
    current_age = 300
    pixels = torch.zeros(2, 3, CHANNELS)
    pixels[..., 0] = 1
    pixels[..., -1] = current_age / MAX_AGE
    original = pixels.clone()
    ages = [current_age, 600, 1200]
    for anchor, (logits, flips) in zip(ages, timing.age_sweep(head, pixels, current_age, ages), strict=True):
        direct = pixels.clone()
        direct[..., -1] = anchor / MAX_AGE
        torch.testing.assert_close(logits, head(direct).movedim(-1, 0))
        assert bool(flips[..., 0].all()) == (anchor > current_age)
        assert not flips[..., 1:].any()
    assert torch.equal(pixels, original)
    mask = torch.ones(2, 3, dtype=torch.bool)
    result = timing.summarize_shift(head(original).movedim(-1, 0), logits, flips, mask)
    assert result["median_margin_delta"] == pytest.approx(5.5)
    assert result["visible_pixels_with_relu_change"] == 1.0
    assert result["visible_pixel_class_flip"] == 1.0
