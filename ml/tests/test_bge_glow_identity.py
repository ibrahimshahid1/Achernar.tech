"""Regression tests for the independent coded-pupil observable."""

import unittest
from dataclasses import replace

import numpy as np

from ml.eval.bge import glow_identity as identity
from ml.eval.bge import glow_identity_study as study


def synthetic_acquisition(*, detector_target=False, reflected=False):
    yy, xx = np.indices((172, 172), dtype=float)
    pupils = tuple(
        identity.Pupil(x, y, 25.0) for x, y in ((45.0, 45.0), (127.0, 45.0), (45.0, 127.0), (127.0, 127.0))
    )
    alignment = identity.Alignment(0.32, -1 if reflected else 1)
    rings = []
    for pupil, amplitude in zip(pupils, (34.0, 21.0, 53.0, 40.0)):
        dx, dy = xx - pupil.x, yy - pupil.y
        radius = np.hypot(dx, dy)
        ring = amplitude * ((radius > 9.0) & (radius < 25.0))
        sector = np.mod(alignment.handedness * (np.arctan2(dy, dx) - 0.32) / (np.pi / 6), 12.0).astype(int)
        rings.append((ring, np.isin(sector, identity.OPEN_SECTORS)))

    rng = np.random.default_rng(28421)
    all_frames = []
    for state, time in zip(("open", *identity.SEQUENCE), (0.0, 1.5, 2.6, 4.2, 6.7)):
        image = 1000.0 + 0.11 * xx + 0.18 * yy + 0.001 * xx * yy
        image += rng.normal(0.0, 0.8, size=xx.shape)
        for index, (ring, in_a) in enumerate(rings):
            if state == "open" or (index == 0 and detector_target):
                image += ring
            else:
                image += ring * (0.035 + 0.93 * (in_a if state == "A" else ~in_a))
            if index == 0:
                # Add structured detector drift with the expected signed code,
                # linear in time at every pixel. Unequal
                # cadence requires interpolation of the outer A observations.
                image += 0.038 * time * ring * (2.0 * in_a - 1.0)
        all_frames.append(identity.Frame(state, time, image, np.zeros(image.shape, dtype=bool), 1.0, 800))
    return all_frames, pupils[0], pupils[1:], alignment


class TestGlowIdentity(unittest.TestCase):
    @staticmethod
    def assess(frames, target, references, alignment):
        return identity.assess(
            frames[0], frames[1:], target, references, alignment=alignment, saturation_adu=4095.0
        )

    def test_signed_code_survives_geometry_orientation_and_reference_flux(self):
        for reflected in (False, True):
            result = self.assess(*synthetic_acquisition(reflected=reflected))
            self.assertTrue(result.optical_response)
            self.assertIsNone(result.stellar_identity)
            self.assertAlmostEqual(result.relative_response, 1.0, delta=0.03)
            self.assertEqual(len(result.references), 3)

    def test_uneven_cadence_cancels_detector_drift(self):
        result = self.assess(*synthetic_acquisition(detector_target=True))
        self.assertEqual(result.reason, "no_measured_pupil_response")
        self.assertAlmostEqual(result.relative_response, 0.0, delta=0.025)
        self.assertIsNone(result.stellar_identity)

    def test_missing_observation_and_bad_settings_abstain(self):
        frames, target, references, alignment = synthetic_acquisition()
        replacement_reasons = (
            (None, "missing_exposure"),
            (replace(frames[1], image=None), "invalid_exposure"),
            (replace(frames[1], midpoint_s=np.nan), "invalid_exposure"),
            (replace(frames[1], midpoint_s=frames[0].midpoint_s), "invalid_exposure_timing"),
            (replace(frames[1], state="B"), "invalid_mask_sequence"),
            (replace(frames[1], gain_setting=1600), "exposure_settings_changed"),
            (replace(frames[1], exposure_s=0.9), "exposure_settings_changed"),
        )
        for replacement, reason in replacement_reasons:
            with self.subTest(reason=reason):
                result = self.assess((frames[0], replacement, *frames[2:]), target, references, alignment)
                self.assertEqual(result.reason, reason)
                self.assertFalse(result.optical_response)
                self.assertIsNone(result.stellar_identity)

    def test_clipping_and_nonfinite_data_cannot_supply_target_evidence(self):
        frames, target, references, alignment = synthetic_acquisition()
        yy, xx = np.indices(frames[0].image.shape)
        in_target = np.hypot(xx - target.x, yy - target.y) <= target.radius
        for unusable in (4095.0, np.nan):
            frame = replace(frames[2], image=np.where(in_target, unusable, frames[2].image))
            result = self.assess((frames[0], frames[1], frame, *frames[3:]), target, references, alignment)
            self.assertEqual(result.reason, "insufficient_target_support")
            self.assertFalse(result.optical_response)
            self.assertIsNone(result.stellar_identity)

    def test_references_need_distinct_spatial_support(self):
        frames, target, references, alignment = synthetic_acquisition()
        for catalog in ((target, *references[1:]), (references[0], *references[:2])):
            result = self.assess(frames, target, catalog, alignment)
            self.assertEqual(result.reason, "overlapping_pupil_support")

    def test_acquisition_pairs_separate_labels_from_measurements(self):
        rows = list(study.trials(study.SEEDS["design"][1], brightness=1))
        study.verify_pairs(rows)
        by_cohort = {row["cohort"]: row for row in rows}
        stellar, ghost = (by_cohort[key] for key in ("stellar", "identical_optical_ghost"))
        self.assertEqual(stellar["observed"], ghost["observed"])
        self.assertEqual(stellar["result"], ghost["result"])
        self.assertGreater(stellar["scorer"]["retained_true_by_optical_response"], 0)
        self.assertGreater(ghost["scorer"]["false_if_used_as_stellar_admission"], 0)
        self.assertTrue(all(row["result"]["stellar_identity"] is None for row in rows))
        for cohort in (
            "detector_shell",
            "scalar_state_mimic",
            "shifted_ghost",
            "quarter_optical",
            "clipped_target",
            "wrong_phase",
            "misregistered_epoch",
        ):
            self.assertFalse(by_cohort[cohort]["result"]["optical_response"], cohort)


if __name__ == "__main__":
    unittest.main()
