import json

import numpy as np
import pytest
from scipy import ndimage

from ml.eval import coc_trex_alignment as native
from ml.eval import coc_trex_rim as rim
from ml.eval import coc_trex_rim_pilot as pilot


@pytest.fixture(scope="module")
def scene():
    rng = np.random.default_rng(12)
    radius, angle = native.R, native.ANGLE
    geometry = native.Geometry(90 - .38 * radius, np.rad2deg(angle), np.zeros_like(radius), 56.)
    regions = rim.sectors(geometry)
    landmarks = ndimage.gaussian_filter(rng.standard_normal(radius.shape), 2.5)
    landmarks *= 9. / np.std(landmarks)
    highlights = 1.3 + .55 * np.sin(3 * angle)
    readout = np.sin(native.Y * .4) * .8 + np.cos(native.X * .85) * 1.4
    speckles = rng.random(radius.shape) < .006
    readout[speckles] += 40.
    early, late = 70 + landmarks + readout, 70 + landmarks * highlights + readout
    plates = [[rim.prepare(field + rng.normal(0, .2, field.shape)) for field in (early, late)]
              for _ in range(2)]
    return regions, landmarks, readout, early, late, rim.enroll(regions, plates)


def test_known_shift_with_fixed_detector_texture_and_gain(scene):
    regions, landmarks, readout, early, _, enrolled = scene
    assert len(enrolled) >= 4
    shifted = ndimage.shift(landmarks, (4, -3), order=1, mode="nearest", prefilter=False)
    now = rim.prepare(1.18 * (70 + shifted + readout) + 4)
    result = rim.compare(now, rim.prepare(early), regions, enrolled)
    assert result["candidate_shift_yx"] == pytest.approx([4, -3], abs=.75)


def test_smooth_gradient_and_additive_pattern_have_no_illumination_enrollment(scene):
    regions, _, _, _, _, _ = scene
    sensor = np.cos(native.X * .48) * 6 + np.sin(native.Y * .32) * 8
    gradient = 0.055 * native.X + 0.04 * native.Y
    plates = [[rim.prepare(a) for a in (70 + sensor, 76 + sensor + gradient)]
              for _ in range(2)]
    assert not rim.enroll(regions, plates)


def test_gain_coupled_detector_only_has_no_illumination_enrollment(scene):
    regions, landmarks, readout, _, _, _ = scene
    contamination = 70 + landmarks + readout
    plates = [[rim.prepare(a) for a in (contamination, 1.2 * contamination + 3)] for _ in range(2)]
    assert not rim.enroll(regions, plates)
    result = rim.compare(plates[0][1], plates[0][0], regions, {})
    assert result["morphology_shift_yx"] == [0, 0]
    assert result["candidate_shift_yx"] is None


def test_substituted_core_does_not_contribute_to_vote(scene):
    regions, _, _, early, _, enrolled = scene
    before = rim.prepare(early)
    core_changed = np.where(native.R <= native.RADIUS + 1, 255., early)
    result = rim.compare(rim.prepare(core_changed), before, regions, enrolled)
    assert result == rim.compare(before, before, regions, enrolled)


def test_unrelated_stationary_texture_cannot_use_enrolled_sectors(scene):
    regions, _, _, early, _, enrolled = scene
    substituted = rim.prepare(early[::-1, ::-1])
    result = rim.compare(substituted, substituted, regions, enrolled)
    assert result["reciprocal_sectors"] == 8
    assert result["enrolled_votes"] >= 4
    assert result["morphology_shift_yx"] == [0, 0]
    assert result["candidate_shift_yx"] is None


def test_flat_clipped_and_spatial_swap_abstain(scene):
    regions, _, _, early, _, enrolled = scene
    previous = rim.prepare(early)
    for changed in (np.full_like(early, 20.), np.full_like(early, 255.), early[::-1, ::-1]):
        fit = rim.compare(rim.prepare(changed), previous, regions, enrolled)
        assert fit["candidate_shift_yx"] is None


def test_instantiated_sectors_cover_search_without_sky_leakage(scene):
    regions, _, _, _, _, _ = scene
    assert len(regions) == 8
    for region in regions:
        for dy, dx in ((-native.MAX_SHIFT, -native.MAX_SHIFT), (native.MAX_SHIFT, native.MAX_SHIFT)):
            y, x = np.where(region.mask)
            rad = native.R[y + region.inner[0].start + dy, x + region.inner[1].start + dx]
            assert rad.min() > native.RADIUS + 1 + rim.FILTER_HALO


def test_reports_serialize_candidate_and_control_counts():
    measurement = dict(candidate_shift_yx=[0., 0.], morphology_shift_yx=[0., 0.], reason="fixture")
    row = dict(measurement=measurement, old_rim_supported=True, all_other_image_checks_clear=True)
    control = dict(measurement=measurement, expected_morphology=[0., 0.], expected_candidate=[0., 0.])
    assert json.loads(json.dumps(pilot.real_summary([row])))["candidate_near_zero"] == 1
    assert json.loads(json.dumps(pilot.control_summary([control])))["candidate"]["accurate"] == 1
