"""Offline synthetic-image tests for the independent focuser guide."""

import copy
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from focuser_calibration import init, verify
from focuser_stars import RECIPE, read_image, reduce, select_plane, star
from test_focuser_calibration import fixture, write_bundle


CENTERS = [(25, 25), (69, 25), (25, 70), (69, 70), (115, 46)]
SHAPE = (96, 141)
GAIN = 1.7
SKY = 600
APERTURE = 10
INNER = 13
OUTER = 17


def exposure(seed, sigma, centers=CENTERS, flux=95000.0):
    rng = np.random.default_rng(seed)
    yy, xx = np.indices(SHAPE)
    expected = np.full(SHAPE, SKY, dtype=float)
    for i, (x, y) in enumerate(centers):
        radial = (xx - x - 0.22) ** 2 + (yy - y + 0.16) ** 2
        expected += flux * (1 + 0.08 * i) / (2 * np.pi * sigma**2) * np.exp(-radial / (2 * sigma**2))
    return (rng.poisson(expected * GAIN) / GAIN + rng.normal(0, 6, SHAPE)).astype(np.float32)


def recipe_for(directory, frames, fits=False):
    recipe = copy.deepcopy(RECIPE)
    recipe.update(
        source="demonstration", linear_mono_adu=True, gain_e_per_adu=GAIN, saturation_adu=50000,
        aperture_radius_px=APERTURE, annulus_inner_px=INNER, annulus_outer_px=OUTER,
        stars=[{"id": name, "x": x, "y": y} for name, (x, y) in zip("ABCDE", CENTERS)],
        frames=[],
    )
    for seed, (name, width) in enumerate(frames.items(), 1280):
        image = exposure(seed, width / math.sqrt(2 * math.log(2)))
        filename = f"{name}.fits" if fits else f"{name}.npy"
        asset = directory / filename
        if fits:
            from astropy.io import fits as fits_io

            fits_io.PrimaryHDU(image).writeto(asset)
        else:
            with asset.open("xb") as output:
                np.save(output, image, allow_pickle=False)
        recipe["frames"].append({"frame": name, "file": filename, "bad_mask": None, "dx": 0, "dy": 0})
    path = directory / "optical-images.json"
    path.write_text(json.dumps(recipe, indent=2) + "\n")
    return path


def image_demo(directory, fits=False):
    init(directory)
    packet, rows, widths = fixture()
    packet["optics"]["reference_method"] = "independent fixed apertures, local sky and shot-noise correction"
    write_bundle(directory, packet, rows)
    recipe_for(directory, widths, fits=fits)


class TestStars(unittest.TestCase):
    def test_bayer_requires_explicit_fixed_phase(self):
        image = np.arange(12 * 14).reshape(12, 14)
        header = {"BAYERPAT": "RGGB"}
        pick = {"pattern": "RGGB", "x": 0, "y": 1}
        target = image[1::2, 0::2]
        np.testing.assert_equal(select_plane(image, header, pick, False), target)
        np.testing.assert_equal(select_plane(image, {}, pick, True), target)
        for other, selection in ((header, None), ({}, pick), (dict(header, YBINNING=2), pick),
                                 (dict(header, XBAYROFF=1), pick), (header, dict(pick, x=2)),
                                 (header, dict(pick, pattern="BGGR"))):
            with self.assertRaises(ValueError):
                select_plane(image, other, selection, False)

    def test_bayer_fits_reads_selected_detector_pixels_unchanged(self):
        try:
            from astropy.io import fits
        except ImportError:
            self.skipTest("Astropy is required for FITS")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "raw.fits"
            signal = exposure(46, 1.5)
            pixels = np.full((2*SHAPE[0], 2*SHAPE[1]), 60000., dtype=np.float64)
            pixels[0::2, 1::2] = signal
            fits.PrimaryHDU(pixels, header=fits.Header({"BAYERPAT": "RGGB"})).writeto(path)
            with self.assertRaisesRegex(ValueError, "explicit cfa_sample"):
                read_image(path, False)
            selected, _ = read_image(path, False, sample=dict(pattern="RGGB", x=1, y=0))
            np.testing.assert_array_equal(selected, signal)

    def test_duplicate_image_recipe_keys_blocked(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "optical-images.json"
            path.write_text('{"source":"demonstration","source":"measured"}')
            with self.assertRaisesRegex(ValueError, "duplicate"):
                reduce(path)

    def test_noise_corrected_area_and_hfr_follow_synthetic_width(self):
        settings = (APERTURE, INNER, OUTER, GAIN, 50000, 50, 1)
        narrow = star(exposure(281, 1.5), None, *CENTERS[0], settings)
        wide = star(exposure(282, 1.85), None, *CENTERS[0], settings)
        self.assertAlmostEqual(narrow["area_px2"], 4 * math.pi * 1.5**2, delta=0.7)
        self.assertAlmostEqual(narrow["hfr_px"], 1.5 * math.sqrt(2 * math.log(2)), delta=0.13)
        self.assertGreater(wide["area_px2"], 1.4 * narrow["area_px2"])
        self.assertGreater(narrow["noise_power_fraction"], 0)

    def test_invalid_mask_and_nonfinite_pixels_rejected(self):
        image = exposure(67, 1.5)
        mask = np.zeros(image.shape, dtype=bool)
        mask[25, 25] = True
        settings = (APERTURE, INNER, OUTER, GAIN, 50000, 50, 1)
        with self.assertRaisesRegex(ValueError, "invalid pixel"):
            star(image, mask, *CENTERS[0], settings)
        image[25, 25] = np.nan
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            star(image, None, *CENTERS[0], settings)

    def test_saturation_and_blend_rejected(self):
        image = exposure(31, 1.45)
        settings = (APERTURE, INNER, OUTER, GAIN, 50000, 50, 1)
        saturated = image.copy()
        saturated[25, 25] = 50000
        with self.assertRaisesRegex(ValueError, "saturated"):
            star(saturated, None, *CENTERS[0], settings)
        yy, xx = np.indices(SHAPE)
        blend = image + 1800 * np.exp(-((xx - 29.9)**2 + (yy - 25.2)**2) / (2 * 1.05**2))
        with self.assertRaisesRegex(ValueError, "secondary peak|centroid moved"):
            star(blend, None, *CENTERS[0], settings)

    def test_aperture_wings_and_low_snr_rejected(self):
        cropped = exposure(89, 2.9)
        settings = (6, INNER, OUTER, GAIN, 50000, 50, 1)
        with self.assertRaisesRegex(ValueError, "truncated stellar wings"):
            star(cropped, None, *CENTERS[0], settings)
        faint = exposure(90, 1.6, flux=2500)
        settings = (APERTURE, INNER, OUTER, GAIN, 50000, 50, 1)
        with self.assertRaisesRegex(ValueError, "SNR below"):
            star(faint, None, *CENTERS[0], settings)

    def test_pixel_reuse_and_demo_array_type_guards(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            path = recipe_for(directory, {"a": 1.8, "b": 1.85})
            receipt = reduce(path)
            self.assertEqual(len(receipt["frames"]), 2)
            (directory / "b.npy").write_bytes((directory / "a.npy").read_bytes())
            with self.assertRaisesRegex(ValueError, "pixel data reused"):
                reduce(path)
            recipe = json.loads(path.read_text())
            recipe["source"] = "measured"
            path.write_text(json.dumps(recipe))
            with self.assertRaisesRegex(ValueError, "expected a linear mono FITS"):
                reduce(path)

    def test_image_demo_reaches_review_receipt_without_promotion(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp) / "demo"
            image_demo(directory)
            receipt = verify(directory)
            self.assertEqual(receipt["status"], "demonstration_only")
            self.assertFalse(receipt["ready_for_supervised_trial_review"])
            quality = receipt["cases"]["high"]["optical"]["landed_area_quality"]
            self.assertEqual(len(quality), 5)
            self.assertLess(max(item["observed_bounds"][1] for item in quality), 1.05)


if __name__ == "__main__":
    unittest.main()
