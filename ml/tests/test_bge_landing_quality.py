"""Tests for the matched image-only landing confirmation."""

import unittest
from dataclasses import replace

import numpy as np
from scipy import special

from ml.eval.bge import landing_quality as quality
from ml.eval.bge import landing_quality_study as study


def frame(sigma, seed, *, dx=0.0, dy=0.0, transmission=1.0):
    yy, xx = np.indices((112, 112), dtype=float)
    image = 450.0 + 0.17 * xx - 0.11 * yy
    for x, y, flux in (
        (27.2, 32.4, 5000.0),
        (75.8, 31.4, 3200.0),
        (33.2, 80.7, 4000.0),
        (77.1, 75.2, 2600.0),
    ):
        horizontal = special.ndtr((xx + 0.5 - x - dx) / sigma) - special.ndtr((xx - 0.5 - x - dx) / sigma)
        vertical = special.ndtr((yy + 0.5 - y - dy) / sigma) - special.ndtr((yy - 0.5 - y - dy) / sigma)
        image += transmission * flux * horizontal * vertical
    image += np.random.default_rng(seed).normal(0.0, 4.0, image.shape)
    return image


def measure(image, mask=None):
    if mask is None:
        mask = np.zeros_like(image, dtype=bool)
    return quality.measure(image, mask, gain=1.6)


class TestLandingQuality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        repeats = [measure(frame(1.0, i, dx=0.22 * i, dy=-0.13 * i)) for i in range(3)]
        cls.references = quality.reference_tracks(repeats)

    def test_reports_blur_in_all_three_measured_features(self):
        evidence = quality.compare(self.references, measure(frame(1.33, 9, dx=-0.25, dy=0.4)))
        self.assertEqual(evidence.reason, "measured")
        self.assertEqual(evidence.matched, 4)
        for feature in ("area", "hfr", "core"):
            self.assertEqual(quality.gate(evidence, feature, 0.10), "flag")

    def test_a_shared_transparency_drop_preserves_the_reference(self):
        evidence = quality.compare(
            self.references, measure(frame(1.0, 15, dx=0.28, dy=-0.18, transmission=0.68))
        )
        self.assertEqual(evidence.reason, "measured")
        for feature in ("area", "hfr", "core"):
            self.assertAlmostEqual(getattr(evidence, feature), 0.0, delta=0.10)

    def test_missing_or_masked_sources_produce_an_unsupported_result(self):
        image = frame(1.0, 14)
        mask = np.zeros_like(image, dtype=bool)
        mask[:, :45] = True
        evidence = quality.compare(self.references, measure(image, mask))
        self.assertEqual(evidence.reason, "insufficient_matches")
        self.assertEqual(quality.gate(evidence, "area", 0.05), "unsupported")
        self.assertEqual(quality.compare((), self.references).reason, "insufficient_reference")

    def test_reference_requires_repeated_spatial_evidence(self):
        extra = replace(self.references[0], x=52.0, y=54.0)
        repeats = ((*self.references, extra), self.references, self.references)
        self.assertEqual(quality.reference_tracks(repeats), self.references)

    def test_calibration_and_scoring_distinguish_decline_from_miss(self):
        def result(good, value, supports=True):
            return {
                "seed": study.validation.SEEDS[0],
                "outcome": "confirmed_visit",
                "independent_good": good,
                "observation": {
                    "reason": "measured" if supports else "insufficient_matches",
                    "reference_tracks": 5,
                    "final_stars": 5,
                    "matched": 5,
                    "area": value,
                    "hfr": value,
                    "core": value,
                },
                "original_budget_allows_extra": True,
            }

        rows = [
            result(True, 0.02),
            result(False, 0.22),
            result(False, 0.01),
            result(True, None, supports=False),
        ]
        cutoff = study._calibrate(rows, "area")
        counts = study._score(rows, {}, "area", cutoff)
        self.assertEqual(counts["original_good"], 2)
        self.assertEqual(counts["original_misses"], 2)
        self.assertEqual(counts["good_flagged"], 0)
        self.assertEqual(counts["good_unsupported"], 1)
        self.assertEqual(counts["misses_flagged"], 1)
        self.assertEqual(counts["unsafe_delivered"], 1)
        self.assertEqual(counts["delivered_good"], 1)


if __name__ == "__main__":
    unittest.main()
