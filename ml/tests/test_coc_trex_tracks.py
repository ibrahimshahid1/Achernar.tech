"""Track association controls with independently constructed equatorial sky motion."""
import numpy as np
import pytest

from ml.eval import coc_trex_alignment as pairwise, coc_trex_tracks as tracks

AGES = [0., 336., 1200., 1020.]


@pytest.fixture(scope="module")
def geometry():
    elevation = 90 - .4 * pairwise.R
    azimuth = np.rad2deg(np.arctan2(pairwise.X - pairwise.CENTER, pairwise.CENTER - pairwise.Y)) % 360
    return pairwise.Geometry(elevation, azimuth, np.zeros_like(elevation), 0.)


def independent_projection(points, age):
    center = pairwise.CENTER
    dy, dx = (points - center).T
    theta = np.deg2rad(.4 * np.hypot(dy, dx))
    phi = np.arctan2(dx, -dy)
    e, n, u = np.sin(theta) * np.sin(phi), np.sin(theta) * np.cos(phi), np.cos(theta)
    angle = 2 * np.pi * age / 86164.0905
    # Straight rotation about north at an equatorial station, in Cartesian ENU.
    moved_e = np.cos(angle) * e + np.sin(angle) * u
    moved_u = np.cos(angle) * u - np.sin(angle) * e
    azimuth = np.arctan2(moved_e, n)
    radius = np.rad2deg(np.arccos(moved_u)) / .4
    return np.column_stack((center - radius * np.cos(azimuth), center + radius * np.sin(azimuth)))


def source_image(points, rng):
    pixels = np.full((480, 480), 24., dtype=np.float32)
    for y, x in points:
        row, col = round(y), round(x)
        patch = np.s_[row - 3:row + 4, col - 3:col + 4]
        distance2 = (pairwise.Y[patch] - y)**2 + (pairwise.X[patch] - x)**2
        pixels[patch] += 28 * np.exp(-distance2 / (2 * .85**2))
    return pixels + rng.normal(0., .35, size=pixels.shape).astype(np.float32)


def exposures(geometry, mode):
    rng = np.random.default_rng(42)
    moving = np.indices((5, 5), dtype=float).reshape(2, -1).T * 43 + 151
    moving += rng.uniform(-7, 7, size=moving.shape)
    fixed = np.asarray([[120, 167], [163, 118], [155, 313], [268, 150], [282, 353],
                        [303, 101], [351, 200], [340, 345], [220, 366], [112, 236]])
    groups = []
    for version in range(3):
        observations = []
        for layer, age in enumerate(AGES):
            points = independent_projection(moving, age)
            if mode == "shifted" and layer == 1:
                points += [4, -3]
            if mode == "masked" and version == 2 and layer == 3:
                points = points[:0]
            if mode in ("fixed", "empty"):
                points = points[:0]
            if mode != "empty":
                points = np.vstack((points, fixed))
            observations.append(pairwise.optical_points(source_image(points, rng), geometry.core))
        groups.append(observations)
    return groups


@pytest.mark.parametrize("mode,ages,stacked,individual", [
    ("sidereal", AGES, True, True),
    ("sidereal", [-age for age in AGES], False, False),
    ("sidereal", [0., 1200., 336., 1020.], False, False),
    ("shifted", AGES, False, False),
    ("masked", AGES, True, False),
    ("fixed", AGES, False, False),
    ("empty", AGES, False, False),
])
def test_consistent_independent_four_epoch_evidence(geometry, mode, ages, stacked, individual):
    result = tracks.measure(geometry, *exposures(geometry, mode), ages)
    assert result["stacked"]["supported"] is stacked, result
    assert result["exact"]["supported"] is individual, result


def test_static_control_reports_actual_fixed_sources(geometry):
    result = tracks.measure(geometry, *exposures(geometry, "fixed"), [0.] * 4, stationary=True)
    assert result["stacked"]["supported"]
    assert result["stacked"]["tracks"] == 10
    assert result["stationary_alias_candidates"] == 10
