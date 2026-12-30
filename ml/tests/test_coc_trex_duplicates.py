"""Exercise the offline TREx score on known image manipulations."""

import numpy as np
import pytest

from ml.eval import coc_integrity, coc_trex_duplicates as probe


@pytest.fixture(scope="module")
def sample():
    x, y = probe.X, probe.Y
    # Independent texture and gradients help identify the global shift and gain.
    base = 42 + 11 * np.sin(x / 14) + 5 * np.cos(y / 8) + 5 * np.sin((x + y) / 4)
    return probe.quantize(np.stack((base + 3, base, base - 3), axis=-1))


@pytest.fixture(scope="module")
def controls(sample):
    return {kind: (a, b) for kind, a, b in probe.controls(sample, np.random.default_rng(124))}


@pytest.mark.parametrize("kind", ["exact", "png"])
def test_pixel_identical_images(controls, kind):
    result, field = probe.diagnose(*controls[kind])
    assert result["decision"] == "identical_crop"
    assert not field.any()


@pytest.mark.parametrize("kind", ["jpeg55", "jpeg85", "noise3", "noise8", "gain_offset", "shift", "combined"])
def test_known_same_scene_changes(controls, kind):
    result, _ = probe.diagnose(*controls[kind])
    assert result["decision"] == "no_coherent_change"


def test_bounded_nuisance_fit(controls):
    fit = probe.diagnose(*controls["shift"])[0]["fit"]
    assert fit["dx_px"] == pytest.approx(-1.75, abs=.12)
    assert fit["dy_px"] == pytest.approx(1.25, abs=.12)
    assert not fit["at_bound"]
    fit = probe.diagnose(*controls["gain_offset"])[0]["fit"]
    assert fit["gain"] == pytest.approx(1.15, abs=.01)
    assert fit["offset_dn"] == pytest.approx(6, abs=.3)


@pytest.mark.parametrize("kind", ["veil6", "veil12", "veil6_noise3", "local_gain"])
def test_coherent_change_does_not_identify_the_source(controls, kind):
    result, field = probe.diagnose(*controls[kind])
    assert result["decision"] == "coherent"
    assert probe.largest_patch(field) >= probe.PATCH


def test_native_probe_can_find_weak_change_under_frozen_veto(controls):
    current, previous = controls["veil2"]
    assert coc_integrity.screen(probe.model_grid(current), probe.model_grid(previous)) == "near_duplicate"
    assert probe.diagnose(current, previous)[0]["decision"] == "coherent"


def test_decline_inadequate_support():
    now = np.zeros((probe.SIDE, probe.SIDE, 3), dtype=np.uint8)
    previous = np.ones_like(now)
    result, field = probe.diagnose(now, previous)
    assert result["decision"] == "unresolved_fit"
    assert not field.any()


def test_connected_patches_keep_polarities_separate():
    field = np.zeros((4, 4), dtype=np.int8)
    field[0, :3] = 1
    field[1, :3] = -1
    field[2, 3] = field[3, 2] = 1
    assert probe.largest_patch(field) == 3
