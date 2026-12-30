import numpy as np

from ml.eval import coc_trex_alignment as alignment
from ml.eval import coc_trex_weak_differential as differential
from ml.eval import coc_trex_weak_exposures as exact
from ml.eval import coc_trex_weak_sky as weak


def test_calibrated_vector_inverse_recovers_native_centers():
    elevation = 90 - alignment.R / 2
    azimuth = np.rad2deg(alignment.ANGLE)
    geometry = alignment.Geometry(elevation, azimuth, np.zeros_like(elevation), 57.)
    yx = np.array([[120, 201], [199, 130], [301, 344], [343, 175]])
    directions = geometry.directions[tuple(yx.T)]
    np.testing.assert_allclose(weak.invert_directions(geometry, directions), yx)


def test_temporal_foreground_removal_erases_static_detector_texture():
    rng = np.random.default_rng(127)
    texture = rng.normal(0, 10, (32, 48))
    plates = np.repeat(texture[None], len(weak.tracks.MINUTES), axis=0)
    np.testing.assert_allclose(weak.point_response(plates), 0, atol=1e-13)
    plates = rng.normal(0, 1, plates.shape)
    np.testing.assert_allclose(weak.point_response(plates + texture), weak.point_response(plates), atol=1e-13)


def test_catalog_trajectory_beats_nulls_and_recovers_interior_translation():
    rng = np.random.default_rng(127)
    shape = (alignment.SIDE, alignment.SIDE)
    centers = np.array([[154, 180], [162, 288], [294, 140], [290, 300]], dtype=float)
    direction = np.array([[.65, .2], [.2, -.65], [-.65, .2], [-.2, -.65]])
    times = np.asarray(weak.tracks.MINUTES)
    points = centers + times[:, None, None] * direction
    stationary = rng.normal(0, 3, shape)
    data = stationary + rng.normal(0, .03, (len(times), *shape))
    for idx, xy in enumerate(points):
        data[idx] += weak.gaussians(shape, xy, amplitude=8.)
    result = weak.measure(data, points, np.full(len(centers), 2.))
    assert result["expected_trajectory_preferred"]
    assert result["epoch_peak_offsets"][-1]["best_offset_yx"] == [0, 0]
    assert result["target_interior_shift_control"]["best_offset_yx"] == list(weak.ARTIFICIAL_SHIFT)
    assert result["constant_detector_injection_max_abs_difference_dn"] < 1e-12


def test_exact_preference_requires_each_endpoint_to_beat_its_swapped_time():
    shape = (80, 80)
    previous_yx = np.array([[30.5, 33.1], [42.2, 44.6]])
    current_yx = previous_yx + (3, -3)
    correct = (current_yx, previous_yx)
    swapped = (previous_yx, current_yx)
    weights = np.ones(len(current_yx))
    previous = weak.gaussians(shape, previous_yx)
    current = weak.gaussians(shape, current_yx)
    assert exact.pair_preferred((current, previous), swapped, correct, weights) == [True, True]
    assert exact.pair_preferred((previous, previous), swapped, correct, weights) == [False, True]
    assert exact.pair_preferred((current, previous), correct, swapped, weights) == [False, False]


def test_differential_compact_signal_cancels_detector_and_distinguishes_displacement():
    rng = np.random.default_rng(127)
    texture = rng.normal(0, 8, (alignment.SIDE, alignment.SIDE))
    first = weak.gaussians(texture.shape, np.array([[225.5, 230.0]]))
    later = weak.gaussians(texture.shape, np.array([[225.5, 236.0]]))
    early_residual = differential.difference(first + texture, texture)
    late_residual = differential.difference(later + texture, texture)
    points = 200 + np.column_stack(np.where(np.ones((82, 76), dtype=bool)))
    expected = points + (0, 6)
    scores = differential.appearance(np.stack((early_residual, late_residual)), points,
                                     dict(sidereal=expected, stationary=points))
    assert scores["correlations"]["sidereal"] > .999
    assert scores["correlations"]["stationary"] < .4
