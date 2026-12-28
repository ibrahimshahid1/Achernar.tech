"""Offline synthetic-image tests for the independent focuser guide."""

import copy
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from focuser_calibration import index_fits, init, verify
from focuser_stars import RECIPE, disk_weights, hfr, read_image, reduce, select_plane, star
from test_focuser_calibration import demo_capture, fixture, write_bundle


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


def recipe_for(directory, frames, fits=False, headers=None, mosaic=False):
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

            header = fits_io.Header(headers[name] if headers else {})
            if mosaic:
                pixels = np.full((2 * SHAPE[0], 2 * SHAPE[1]), 60000, dtype=np.float32)
                pixels[0::2, 1::2] = image
                image = pixels
                header["BAYERPAT"] = "RGGB"
                recipe["cfa_sample"] = dict(pattern="RGGB", x=1, y=0)
            fits_io.PrimaryHDU(image, header=header).writeto(asset)
        else:
            with asset.open("xb") as output:
                np.save(output, image, allow_pickle=False)
        recipe["frames"].append({"frame": name, "file": filename, "bad_mask": None, "dx": 0, "dy": 0})
    path = directory / "optical-images.json"
    path.write_text(json.dumps(recipe, indent=2) + "\n")
    return path


def image_demo(directory, fits=False, mosaic=False):
    init(directory)
    packet, rows, widths = fixture()
    packet["optics"]["reference_method"] = "independent fixed apertures, local sky and shot-noise correction"
    write_bundle(directory, packet, rows)
    recipe_for(directory, widths, fits=fits, headers={row[3]: demo_capture(row) for row in rows["optical"]},
               mosaic=mosaic)


class TestIndex(unittest.TestCase):
    def setUp(self):
        try:
            from astropy.io import fits
        except ImportError:
            self.skipTest("Astropy is required for FITS")
        self.fits = fits
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name) / "demo"
        image_demo(self.folder, fits=True, mosaic=True)
        self.path = self.folder / "optical-images.json"
        self.recipe = json.loads(self.path.read_text())
        self.directory = self.folder / "captures"
        self.directory.mkdir()
        for i, item in enumerate(self.recipe["frames"]):
            (self.folder / item["file"]).rename(self.directory / f"{60-i:03d}.fits")
        self.path.write_text(json.dumps(dict(self.recipe, frames=RECIPE["frames"])))

    def test_reversed_filenames_match_by_utc_and_leave_translation_for_review(self):
        original = self.path.read_bytes()
        draft = index_fits(self.folder, "captures")
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(len(draft["frames"]), 60)
        for row, reference in zip(draft["frames"], self.recipe["frames"], strict=True):
            self.assertEqual(row["frame"], reference["frame"])
            self.assertIsNone(row["dx"])
            self.assertIsNone(row["dy"])
            row.update(dx=0, dy=0)
        self.assertEqual(draft["frames"][0]["file"], "captures/060.fits")
        self.path.write_text(json.dumps(draft))
        receipt = verify(self.folder)
        self.assertEqual(receipt["status"], "demonstration_only")
        with self.fits.open(self.directory / "060.fits", mode="update") as hdus:
            hdus[0].header["OBJECT"] = "Changed after indexing"
        with self.assertRaisesRegex(ValueError, "indexed FITS bytes changed"):
            verify(self.folder)
        with self.assertRaisesRegex(ValueError, "preserve existing"):
            index_fits(self.folder, "captures")

    def test_wrong_position_or_duplicate_timestamp_blocks_pairing(self):
        target = self.directory / "060.fits"
        with self.fits.open(target, mode="update") as hdus:
            hdus[0].header["FOCPOS"] = 991
        with self.assertRaisesRegex(ValueError, "FOCPOS conflicts"):
            index_fits(self.folder, "captures")
        with self.fits.open(target, mode="update") as hdus:
            hdus[0].header["FOCPOS"] = 1000
            hdus[0].header["DATE-OBS"] = self.fits.getval(self.directory / "059.fits", "DATE-OBS")
        with self.assertRaisesRegex(ValueError, "same log row"):
            index_fits(self.folder, "captures")
        with self.fits.open(target, mode="update") as hdus:
            hdus[0].header["DATE-OBS"] = "2026-12-28T23:30:01.051"
        with self.assertRaisesRegex(ValueError, "within 50 ms"):
            index_fits(self.folder, "captures")

    def test_index_rejects_partial_foreign_or_duplicate_capture_sets(self):
        with self.assertRaisesRegex(ValueError, "inside the session"):
            index_fits(self.folder, "..")
        with self.assertRaisesRegex(ValueError, "one FITS"):
            index_fits(self.folder, ".")
        (self.directory / "060.fits").write_bytes((self.directory / "059.fits").read_bytes())
        with self.assertRaisesRegex(ValueError, "duplicate exposure pixels"):
            index_fits(self.folder, "captures")

    def test_no_implicit_bayer_phase(self):
        self.path.write_text(json.dumps(RECIPE))
        with self.assertRaisesRegex(ValueError, "explicit cfa_sample"):
            index_fits(self.folder, "captures")


class TestStars(unittest.TestCase):
    def test_disk_pixel_intersections_conserve_aperture_area(self):
        y, x = np.mgrid[-8:9, -8:9]
        for dx, dy in ((0., 0.), (.5, .5), (.237, .42)):
            for radius in (.15, .5, 1.3, 4.125, 7.75):
                weights = disk_weights(x - dx, y - dy, radius)
                self.assertLessEqual(abs(weights.sum() - math.pi * radius**2), 1.e-10)
                self.assertGreaterEqual(weights.min(), -1.e-12)
                self.assertLessEqual(weights.max(), 1 + 1.e-12)

    def test_pixel_phase_alone_cannot_qualify_as_a_focus_curve(self):
        # Constant circular optical PSF integrated into pixels at different
        # pointing phases. The same variation appears on a CFA sublattice.
        rng = np.random.default_rng(924741)
        settings = (8, 11, 16, GAIN, 64000, 50, 1)
        y, x = np.indices(SHAPE)
        for sigma in (.48, 1.1, 1.3, 1.5):
            areas, radii = [], []
            for phase in (.065, .49, .26, .065, .26, .49):
                def along(length):
                    q = (np.arange(length + 1) - 25.5 - phase) / (math.sqrt(2) * sigma)
                    return np.diff([math.erf(v) / 2 for v in q])

                integrated = np.outer(along(SHAPE[0]), along(SHAPE[1]))
                areas.append(1 / (integrated**2).sum())
                center = 25 + phase
                use = (x - center)**2 + (y - center)**2 <= 8**2
                radii.append(hfr(integrated[use], x[use], y[use], center, center, 8))
                expected = SKY + 85_000 * integrated
                image = rng.poisson(expected * GAIN) / GAIN + rng.normal(0, 5, SHAPE)
                if sigma < 1:
                    with self.assertRaisesRegex(ValueError, "undersampled"):
                        star(image, None, center, center, settings)
                else:
                    star(image, None, center, center, settings)
            if sigma < 1:
                self.assertGreater(max(areas) / min(areas), 1.25)
                self.assertGreater(max(radii) / min(radii), 1.25)
            else:
                self.assertLess(max(areas) / min(areas), 1.002)
                self.assertLess(max(radii) - min(radii), .10)

    def test_real_mosaic_fits_capture_provenance_and_session(self):
        try:
            from astropy.io import fits
        except ImportError:
            self.skipTest("Astropy is required for FITS")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "demo"
            image_demo(path, fits=True, mosaic=True)
            result = verify(path)
            self.assertFalse(result["ready_for_supervised_trial_review"])
            self.assertEqual(result["stellar_reduction"]["frames"]["high-1-0"]["capture"]["ISOSPEED"], 800)
            with fits.open(path / "high-1-0.fits", mode="update") as hdus:
                hdus[0].header["INSTRUME"] = "Second camera"
            with self.assertRaisesRegex(ValueError, "FITS camera"):
                verify(path)

    def test_measured_fits_without_header_cannot_pass(self):
        try:
            import astropy
        except ImportError:
            self.skipTest("Astropy is required for FITS")
        with tempfile.TemporaryDirectory() as folder:
            path = recipe_for(Path(folder), {"partial": 2}, fits=True)
            recipe = json.loads(path.read_text())
            recipe["source"] = "measured"
            path.write_text(json.dumps(recipe))
            with self.assertRaisesRegex(ValueError, "metadata"):
                reduce(path)

    def test_cfa_card_duplicates_and_declared_sensor_limits(self):
        try:
            from astropy.io import fits
        except ImportError:
            self.skipTest("Astropy is required for FITS")
        for key in ("SATURATE", "LINMAX1", "BAYERPAT"):
            with self.subTest(card=key), tempfile.TemporaryDirectory() as folder:
                path = recipe_for(Path(folder), {"one": 1.8}, fits=True, mosaic=True)
                with fits.open(path.parent / "one.fits", mode="update") as hdus:
                    hdus[0].header.append((key, "BGGR" if key == "BAYERPAT" else 4095))
                with self.assertRaisesRegex(ValueError, "saturated|duplicate FITS"):
                    reduce(path)

    def test_image_outside_bundle_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "demo"
            image_demo(path)
            file = path / "low-0-0.npy"
            moved = file.rename(path.parent / "outside.npy")
            file.symlink_to(moved)
            with self.assertRaisesRegex(ValueError, "inside bundle"):
                verify(path)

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
