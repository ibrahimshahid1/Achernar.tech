"""Independent point-and-rim controls for the offline TREx alignment probe."""
import numpy as np
import pytest
from scipy import ndimage

from ml.eval import coc_trex_alignment as candidate


@pytest.fixture(scope="module")
def geometry():
    elevation = 90 - .4 * candidate.R
    azimuth = np.rad2deg(np.arctan2(candidate.X - candidate.CENTER, candidate.CENTER - candidate.Y)) % 360
    return candidate.Geometry(elevation, azimuth, np.zeros_like(elevation), latitude=55.)


def render_starfield(positions, fluxes, rim):
    result = rim.copy()
    for (y, x), flux in zip(positions, fluxes, strict=True):
        if not np.isfinite(y + x):
            continue
        y0, x0 = int(y), int(x)
        cut = np.s_[y0 - 4:y0 + 5, x0 - 4:x0 + 5]
        radius2 = (candidate.Y[cut] - y)**2 + (candidate.X[cut] - x)**2
        result[cut] += flux * np.exp(-radius2 / (2 * .85**2))
    return result


@pytest.fixture(scope="module")
def scene():
    rng = np.random.default_rng(2421)
    stars = np.indices((9, 9)).reshape(2, -1).T * 34. + 104
    stars += rng.uniform(-8, 8, size=stars.shape)
    stars = stars[np.linalg.norm(stars - candidate.CENTER, axis=1) <= 155]
    flux = rng.uniform(15, 45, size=stars.shape[0])
    texture = ndimage.gaussian_filter(rng.normal(0, 1, size=(480, 480)), 1.5)
    bezel = 26 + np.where(candidate.R > 196, 120 * texture, 0)
    return stars, flux, bezel


def measure(current, previous, geometry, age):
    return candidate.compare(candidate.prepare(current, geometry), candidate.prepare(previous, geometry),
                             geometry, age)


@pytest.mark.parametrize("age", [0., 3., 336., 1200.])
def test_points_track_sidereal_motion_and_fixed_rim(age, scene, geometry):
    old_points, flux, rim = scene
    new_points = geometry.project(old_points, age)
    if age >= 336:
        assert np.median(new_points[:, 1] - old_points[:, 1]) < -1
    previous = render_starfield(old_points, flux, rim)
    current = render_starfield(new_points, flux, rim)
    veil = 8 * np.exp(-((candidate.Y - 250)**2 + (candidate.X - 220)**2) / (2 * 55**2))
    result = measure(1.12 * current + 3 + veil, previous, geometry, age)
    assert result["decision"] == "aligned", result
    assert np.linalg.norm(result["stars"]["shift_yx"]) < .3
    assert result["rim"]["shift_yx"] == [0., 0.]


@pytest.mark.parametrize("kind,expected", [
    ("whole", "global_shift"), ("interior", "inconsistent_shifts"), ("rim", "inconsistent_shifts"),
    ("bezel_only", "unverified_core"), ("swapped", "unverified_core"), ("flat", "unverified_core"),
    ("no_rim", "unverified_rim"),
])
def test_translation_or_missing_evidence_never_aligns(kind, expected, scene, geometry):
    points, flux, rim = scene
    previous = render_starfield(points, flux, rim)
    current = render_starfield(geometry.project(points, 1200), flux, rim)
    shifted = ndimage.shift(current, (4, -3), order=1, mode="nearest", prefilter=False)
    center = candidate.R <= candidate.RADIUS + 1
    rng = np.random.default_rng(39)
    other = render_starfield(rng.uniform(139, 341, (len(points), 2)), flux, rim)
    alternatives = {
        "whole": shifted, "interior": np.where(center, shifted, current),
        "rim": np.where(center, current, shifted), "bezel_only": rim,
        "swapped": other, "flat": rng.normal(22, .1, size=rim.shape),
        "no_rim": np.where(center, current, 26),
    }
    result = measure(alternatives[kind], previous, geometry, 1200)
    assert result["decision"] == expected, result
    if kind in ("whole", "interior"):
        assert result["stars"]["shift_yx"] == pytest.approx([4, -3], abs=.3)


def test_stationary_interior_is_not_sidereal(scene, geometry):
    points, flux, rim = scene
    source = render_starfield(points, flux, rim)
    assert measure(source, source, geometry, 1200)["decision"] == "unverified_core"


def test_single_pixel_artifacts_do_not_supply_optical_points(geometry, scene):
    _, _, rim = scene
    source = rim.copy()
    source[216:260:10, 193:270:10] += 40
    assert not len(candidate.prepare(source, geometry).stars.yx)


def test_equatorial_zenith_moves_west_by_sidereal_angle():
    elevation = 90 - .4 * candidate.R
    azimuth = np.rad2deg(np.arctan2(candidate.X - candidate.CENTER, candidate.CENTER - candidate.Y)) % 360
    at_equator = candidate.Geometry(elevation, azimuth, np.zeros_like(elevation), latitude=0.)
    center = candidate.CENTER
    dose = 1200.
    expected_west = 360 * dose / (86164.0905 * .4)
    displacement = at_equator.project(np.array([[center, center]]), dose)[0] - center
    assert displacement == pytest.approx([0., -expected_west], abs=.015)


def test_neither_unmeasured_nor_negative_time_is_eligible(geometry, scene):
    _, _, rim = scene
    for age in (-1, np.nan):
        with pytest.raises(ValueError, match="nonnegative"):
            measure(rim, rim, geometry, age)
