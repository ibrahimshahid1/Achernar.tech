"""Regression tests for the offline focuser-calibration evidence gate."""

import copy
import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from focuser_calibration import FILES, TEMPLATE, Invalid, init, verify


def fixture():
    packet = copy.deepcopy(TEMPLATE)
    packet["source"] = "demonstration"
    packet["identity"].update(
        session_id="demo-01", started_at="2026-12-28T18:20:00-05:00", operator="Demo Observer",
        rig_id="Z114-demo", device_id="ESP32-demo", hardware_revision="saddle-demo",
        firmware="demo-fw-1", configuration_id="demo-settings-a", optical_train="Z114 and EOS R50 at prime focus",
    )
    packet["motion"].update(
        mode="absolute", position_source="device", feedback="open_loop", positive_direction="outward",
        origin_verified=True, origin_evidence="demo-origin.jpg", safe_envelope_evidence="demo-envelope.txt",
        stop_evidence="demo-stop.txt", clear_min=30, clear_max=1970, operating_min=100,
        operating_max=1900, clearance_steps=40, max_move_steps=100, max_run_travel_steps=800, settle_ms=800,
        arrival_tolerance_steps=0, compensation_owner="off", firmware_backlash_enabled=False,
        achernar_backlash_enabled=False, compensation_evidence="demo-controls.txt", hidden_in_steps=0,
        hidden_out_steps=0, temperature_compensation_off=True, final_approach="outward", preload_steps=24,
    )
    packet["metrology"].update(instrument="independent 1-µm comparator", reading_error_um=0.5)
    packet["optics"].update(
        f_ratio=3.95, wavelength_nm=550, focal_plane_um_per_drawtube_um=1,
        mapping_evidence="native prime focus demonstration", reference_method="fixed aperture curve of growth",
        reference_star_ids=["A", "B", "C", "D", "E"],
    )
    packet["load_cases"] = [
        {"id": case, "altitude_deg": altitude, "temperature_start_c": 10.0, "temperature_end_c": 9.8,
         "load_description": "camera and supported cables", "evidence": f"{case}-demo-log.txt", "optical_start_target": 1000}
        for case, altitude in (("low", 25), ("high", 75))
    ]
    rows = {name: [] for name in FILES}
    widths = {}
    for case, lost in (("low", 12), ("high", 14)):
        for cycle in range(3):
            for name, sign in (("inward", -1), ("outward", 1)):
                start, end = 850 - sign * 100, 850 + sign * 100
                rows["scale"].append([case, cycle, name, start, start, start * 2, end, end, end * 2])
                for index, step in enumerate([24, 0, 6, 12, 20, 28, 36]):
                    position = 1000 + sign * step
                    travel = step if index == 0 else max(0, step - lost - (cycle % 2))
                    rows["reversal"].append([case, cycle, name, index, position, position, 2000 + sign * 2 * travel])
            rows["stability"].append([case, cycle, 1000, 1000, 1000, 1000, 2000, 2000 + 0.2 * cycle, 2000.5, 126])
        visits = [
            ("anchor", 1000, 1.8),
            ("scan", 980, 2.6), ("scan", 997, 1.94),
            ("scan", 1000, 1.79), ("scan", 1003, 1.94), ("scan", 1020, 2.63),
            ("landing", 1000, 1.81), ("landing", 1000, 1.79), ("landing", 1000, 1.8),
            ("anchor", 1000, 1.79),
        ]
        for visit, (kind, position, width) in enumerate(visits):
            for frame in range(3):
                rows["optical"].append([
                    case, visit, kind, f"{case}-{visit}-{frame}", 20 * visit + frame + 1, position - 25, (position - 25) * 2,
                    position, position, "outward", position * 2, "direct", "direct",
                ])
                widths[f"{case}-{visit}-{frame}"] = width
    return packet, rows, widths


def write_bundle(directory, packet, rows):
    (directory / "manifest.json").write_text(json.dumps(packet))
    for name, columns in FILES.items():
        with (directory / f"{name}.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(columns)
            writer.writerows(rows[name])


class TestCalibration(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name) / "calibration"
        init(self.directory)
        self.packet, self.rows, widths = fixture()
        self.stars = {
            frame: {"stars": {
                star: {"hfr_px": width, "area_px2": width**2 * 9}
                for star in self.packet["optics"]["reference_star_ids"]
            }}
            for frame, width in widths.items()
        }

    def check(self, mechanical_only=False):
        write_bundle(self.directory, self.packet, self.rows)
        evidence = {
            "source": self.packet["source"], "frames": self.stars,
            "recipe_sha256": hashlib.sha256((self.directory / "optical-images.json").read_bytes()).hexdigest(),
        }
        with patch("focuser_stars.reduce", return_value=evidence):
            return verify(self.directory, mechanical_only)

    def test_demo_cannot_authorize_trial(self):
        receipt = self.check()
        self.assertEqual(receipt["status"], "demonstration_only")
        self.assertFalse(receipt["ready_for_supervised_trial_review"])
        self.assertAlmostEqual(receipt["drawtube_half_zone_um"], 17.16275)
        self.assertEqual(receipt["cases"]["low"]["um_per_step"], 2.0)
        self.assertEqual(receipt["cases"]["low"]["reversal_kind"], "raw_lost_motion")
        self.assertGreater(receipt["cases"]["high"]["minimum_preload_from_sampled_reversals_steps"], 15)

    def test_mechanical_review_does_not_require_optical_assets(self):
        self.packet["optics"]["reference_method"] = None
        write_bundle(self.directory, self.packet, self.rows)
        (self.directory / "optical.csv").unlink()
        receipt = verify(self.directory, mechanical_only=True)
        self.assertFalse(receipt["ready_for_supervised_trial_review"])
        self.assertEqual(receipt["status"], "mechanical_evidence_review_only")
        self.assertNotIn("optical.csv", receipt["input_sha256"])

    def test_measured_records_only_clear_review_gate(self):
        self.packet["source"] = "measured"
        receipt = self.check()
        self.assertTrue(receipt["ready_for_supervised_trial_review"])
        self.assertEqual(receipt["status"], "evidence_passed_for_supervised_trial_review")

    def test_firmware_owner_reports_residual_not_raw(self):
        self.packet["motion"].update(compensation_owner="firmware", firmware_backlash_enabled=True)
        self.assertEqual(self.check()["cases"]["high"]["reversal_kind"], "operating_residual")
        self.packet["motion"]["achernar_backlash_enabled"] = True
        with self.assertRaisesRegex(Invalid, "single effective owner"):
            self.check()

    def test_relative_origin_must_be_known(self):
        self.packet["motion"].update(mode="relative", position_source="emulated")
        self.check()
        self.packet["motion"]["position_source"] = "unknown_after_reconnect"
        with self.assertRaisesRegex(Invalid, "position_source"):
            self.check()

    def test_reversed_native_axis_requires_mapping_review(self):
        self.packet["source"] = "measured"
        self.packet["motion"]["positive_direction"] = "inward"
        for name, rows in self.rows.items():
            for row in rows:
                for index, key in enumerate(FILES[name]):
                    if key in {"target", "reported"} or key.endswith(("_target", "_reported")):
                        row[index] = 2000 - row[index]
        receipt = self.check()
        self.assertEqual(receipt["status"], "direction_mapping_review_required")
        self.assertFalse(receipt["ready_for_supervised_trial_review"])

    def test_optical_frames_cannot_be_reused_across_load_cases(self):
        self.rows["optical"][-1][3] = self.rows["optical"][0][3]
        with self.assertRaisesRegex(Invalid, "frame ID was reused"):
            self.check()

    def test_hidden_excursions_must_fit(self):
        self.packet["motion"].update(compensation_owner="firmware", firmware_backlash_enabled=True, hidden_in_steps=31)
        with self.assertRaisesRegex(Invalid, "hidden excursions"):
            self.check()

    def test_command_counter_cannot_substitute_for_drawtube_motion(self):
        for row in self.rows["reversal"]:
            row[-1] = 2000
        with self.assertRaisesRegex(Invalid, "preload did not travel"):
            self.check()

    def test_repeatability_requires_distinct_cycles(self):
        self.rows["scale"][2][1] = self.rows["scale"][0][1]
        with self.assertRaisesRegex(Invalid, "distinct scale repeats"):
            self.check()

    def test_unsafe_reversal_increment_is_rejected(self):
        self.packet["motion"]["max_move_steps"] = 5
        with self.assertRaisesRegex(Invalid, "per-move limit"):
            self.check()

    def test_short_preload_blocks_final_gate(self):
        self.packet["motion"]["preload_steps"] = 10
        self.check(mechanical_only=True)
        with self.assertRaisesRegex(Invalid, "final approach preload"):
            self.check()

    def test_loaded_creep_rejected_even_with_same_reported_position(self):
        self.rows["stability"][4][8] += 15
        with self.assertRaisesRegex(Invalid, "creeps"):
            self.check()

    def test_optical_plateau_and_inconsistent_star_count_are_rejected(self):
        original = copy.deepcopy(self.stars)
        for frame in self.stars.values():
            for star in frame["stars"].values():
                star["hfr_px"] = 1.8
        with self.assertRaisesRegex(Invalid, "minimum must lie inside|scan wings"):
            self.check()
        self.stars = original
        self.stars[self.rows["optical"][3][3]]["stars"].pop("E")
        with self.assertRaisesRegex(Invalid, "reference stars"):
            self.check()

    def test_wrong_or_drifting_landing_rejected(self):
        original = copy.deepcopy(self.stars)
        for row in self.rows["optical"]:
            if row[2] == "landing":
                for star in self.stars[row[3]]["stars"].values():
                    star["hfr_px"] += 0.5
        with self.assertRaisesRegex(Invalid, "landing misses"):
            self.check()
        self.stars = original
        for row in self.rows["optical"][-3:]:
            row[-3] += 10
        with self.assertRaisesRegex(Invalid, "anchor positions drifted"):
            self.check()

    def test_area_distance_is_a_separate_gate_from_hfr(self):
        for row in self.rows["optical"]:
            if row[2] == "landing":
                for star in self.stars[row[3]]["stars"].values():
                    star["area_px2"] *= 1.15
        with self.assertRaisesRegex(Invalid, "area outside_limit"):
            self.check()

    def test_area_scatter_crossing_limit_is_ambiguous(self):
        for row in self.rows["optical"]:
            if row[2] == "landing" and row[3].endswith("-2"):
                for star in self.stars[row[3]]["stars"].values():
                    star["area_px2"] *= 1.07
        with self.assertRaisesRegex(Invalid, "area ambiguous"):
            self.check()

    def test_travel_counts_reposition_and_final_approach(self):
        route = self.check()["cases"]["low"]["optical"]
        self.assertEqual(route["recorded_logical_travel_steps"], 500)
        self.packet["motion"]["max_run_travel_steps"] = 499
        with self.assertRaisesRegex(Invalid, "cumulative travel budget"):
            self.check()

    def test_recorded_chunks_checked_including_hidden_allowance(self):
        self.packet["motion"].update(
            compensation_owner="firmware", firmware_backlash_enabled=True, hidden_in_steps=2,
            max_run_travel_steps=600,
        )
        for row in self.rows["optical"][:3]:
            row[-2] = "990 975"
        receipt = self.check()
        self.assertGreater(receipt["cases"]["low"]["optical"]["hidden_travel_allowance_steps"],
                           receipt["cases"]["high"]["optical"]["hidden_travel_allowance_steps"])
        self.packet["motion"]["max_run_travel_steps"] = 583
        with self.assertRaisesRegex(Invalid, "cumulative travel budget"):
            self.check()
        self.packet["motion"]["max_run_travel_steps"] = 800
        for row in self.rows["optical"][:3]:
            row[-1] = "985 980 1000"
        with self.assertRaisesRegex(Invalid, "final approach path reversed"):
            self.check()

    def test_template_never_validates_and_existing_directory_is_preserved(self):
        with self.assertRaisesRegex(Invalid, "source"):
            verify(self.directory)
        with self.assertRaises(FileExistsError):
            init(self.directory)


if __name__ == "__main__":
    unittest.main()
