"""Tests for the offline loaded-return comparison worksheet."""

import csv
import json
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import focuser_calibration as cal
import focuser_return as returns
from test_focuser_calibration import fixture, write_bundle


class TestFocuserReturn(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.directory = self.root / "worksheet"
        returns.init(self.directory)
        self.packet = json.loads((self.directory / "manifest.json").read_text())
        self.packet.update(
            source="demonstration",
            session_id="paired-demo",
            rig_id="Z114-demo",
            device_id="ESP32-demo",
            configuration_id="demo-settings-a",
            compensation_owner="off",
            target_steps=1000,
            settle_s=0.8,
            instrument="signed independent comparator",
            reading_error_um=0.5,
            load_cases=[{"id": "low", "altitude_deg": 25, "load_description": "camera and supported cables"}],
        )
        self.rows = [
            ["low", "outward", "1", "direct", "2026-12-29T00:00:10Z", 1000, 100, "D1", "", "", ""],
            [
                "low",
                "outward",
                "1",
                "reseat",
                "2026-12-29T00:00:40Z",
                1000,
                102,
                "R1",
                "2026-12-29T00:00:30Z",
                1000,
                101,
            ],
            [
                "low",
                "outward",
                "2",
                "reseat",
                "2026-12-29T00:01:20Z",
                1000,
                103,
                "R2",
                "2026-12-29T00:01:10Z",
                1000,
                102,
            ],
            ["low", "outward", "2", "direct", "2026-12-29T00:01:40Z", 1000, 101, "D2", "", "", ""],
            ["low", "outward", "3", "direct", "2026-12-29T00:02:00Z", 1000, 99, "D3", "", "", ""],
            [
                "low",
                "outward",
                "3",
                "reseat",
                "2026-12-29T00:02:40Z",
                1000,
                97,
                "R3",
                "2026-12-29T00:02:30Z",
                1000,
                101,
            ],
        ]

    def summarize(self, receipt=None):
        (self.directory / "manifest.json").write_text(json.dumps(self.packet))
        with (self.directory / "returns.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(returns.COLUMNS)
            writer.writerows(self.rows)
        return returns.summarize(self.directory, receipt)

    def test_scaffold_requires_observations_and_never_replaces_directory(self):
        self.assertEqual((self.directory / "returns.csv").read_text(), ",".join(returns.COLUMNS) + "\n")
        with self.assertRaisesRegex(cal.Invalid, "source"):
            returns.summarize(self.directory)
        with self.assertRaises(FileExistsError):
            returns.init(self.directory)

    def test_paired_differences_and_bounded_repeatability_in_um(self):
        report = self.summarize()
        self.assertEqual(report["status"], "demonstration_only")
        self.assertEqual(report["positive_displacement"], "outward")
        outward = report["cases"]["low"]["outward"]
        self.assertEqual(outward["pair_count"], 3)
        self.assertEqual(outward["direct"]["sample_sd_um"], 1)
        self.assertEqual(outward["direct"]["peak_to_peak"], {"um": 2, "um_bounds": [1, 3]})
        self.assertEqual(outward["reseat_minus_direct"]["median"], {"um": 2, "um_bounds": [1, 3]})
        self.assertEqual(outward["reseat_minus_direct"]["peak_to_peak"], {"um": 4, "um_bounds": [2, 6]})
        self.assertEqual(outward["reseat_minus_probe_center"]["max_abs"], {"um": 4, "um_bounds": [3, 5]})
        self.assertEqual(outward["pairs"][1]["route_order"], ["reseat", "direct"])
        self.assertEqual(outward["pairs"][2]["reseat_minus_probe_center"], {"um": -4, "um_bounds": [-5, -3]})

    def test_signed_step_bounds_via_real_mechanical_receipt_format(self):
        directory = self.root / "calibration"
        directory.mkdir()
        packet, rows, _ = fixture()
        write_bundle(directory, packet, rows)
        receipt_data = cal.verify(directory, mechanical_only=True)
        receipt = self.root / "calibration.json"
        receipt.write_text(json.dumps(receipt_data))
        report = self.summarize(receipt)
        low, high = receipt_data["cases"]["low"]["um_per_step_bounds"]
        data = report["cases"]["low"]["outward"]["pairs"][2]["reseat_minus_probe_center"]
        self.assertEqual(data["steps"], -2)
        self.assertEqual(data["steps_bounds"], [-5 / low, -3 / high])
        self.assertIn("calibration_receipt", report["input_sha256"])
        self.packet["source"] = "measured"
        with self.assertRaisesRegex(cal.Invalid, "sources disagree"):
            self.summarize(receipt)
        self.packet["source"] = "demonstration"
        self.packet["load_cases"][0]["altitude_deg"] = 30
        with self.assertRaisesRegex(cal.Invalid, "altitude_deg does not match"):
            self.summarize(receipt)

    def test_incomplete_and_mixed_direction_pairs_cannot_supply_replication(self):
        self.rows.pop()
        with self.assertRaisesRegex(cal.Invalid, "pair 3"):
            self.summarize()
        self.rows.pop()
        for row in self.rows[1:3]:
            row[1] = "inward"
        with self.assertRaisesRegex(cal.Invalid, "at least three paired trials"):
            self.summarize()

    def test_reject_out_of_range_and_short_settle(self):
        directory = self.root / "calibration"
        directory.mkdir()
        packet, rows, _ = fixture()
        write_bundle(directory, packet, rows)
        receipt = self.root / "calibration.json"
        receipt.write_text(json.dumps(cal.verify(directory, mechanical_only=True)))
        self.packet["target_steps"] = 99999
        with self.assertRaisesRegex(cal.Invalid, "operating interval"):
            self.summarize(receipt)
        self.packet.update(target_steps=1000, settle_s=0.05)
        with self.assertRaisesRegex(cal.Invalid, "shorter than"):
            self.summarize(receipt)
        self.packet["settle_s"] = 0.8
        self.rows[1][8] = "2026-12-29T00:00:39.900Z"
        with self.assertRaisesRegex(cal.Invalid, "cannot accommodate settling"):
            self.summarize(receipt)

    def test_complete_groups_keep_load_and_physical_direction_separate(self):
        self.packet["load_cases"].append(
            {"id": "high", "altitude_deg": 80, "load_description": "camera and hanging cables"}
        )
        original = list(self.rows)
        for case, direction, minutes, shift in [("low", "inward", 10, 2), ("high", "outward", 20, -2)]:
            for row in original:
                copy = list(row)
                copy[0], copy[1] = case, direction
                copy[7] = f"{case}-{direction}-{row[7]}"
                for index in (4, 8):
                    if row[index]:
                        copy[index] = (
                            datetime.fromisoformat(row[index]) + timedelta(minutes=minutes)
                        ).isoformat()
                if row[3] == "reseat":
                    copy[6] += shift
                self.rows.append(copy)
        report = self.summarize()["cases"]
        self.assertEqual(report["low"]["outward"]["reseat_minus_direct"]["median"]["um"], 2)
        self.assertEqual(report["low"]["inward"]["reseat_minus_direct"]["median"]["um"], 4)
        self.assertEqual(report["high"]["outward"]["reseat_minus_direct"]["median"]["um"], 0)

    def test_reused_trace_interleaved_probe_and_wrong_readback_are_rejected(self):
        self.rows[1][7] = "D1"
        with self.assertRaisesRegex(cal.Invalid, "duplicate attempt trace_id"):
            self.summarize()
        self.rows[1][7] = "R1"
        self.rows[1][8] = "2026-12-29T00:00:09Z"
        with self.assertRaisesRegex(cal.Invalid, "within this attempt"):
            self.summarize()
        self.rows[1][8] = "2026-12-29T00:00:30Z"
        self.rows[1][9] = 1001
        with self.assertRaisesRegex(cal.Invalid, "probe readback differs"):
            self.summarize()


if __name__ == "__main__":
    unittest.main()
