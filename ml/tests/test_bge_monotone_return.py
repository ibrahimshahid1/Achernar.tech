"""Tests for loaded monotone probing and the registered correction rule."""

import unittest
from math import sqrt
from unittest.mock import patch

from ml.eval.bge import monotone_return as policy
from ml.eval.bge import monotone_return_study as study


def stars(position, optimum, count=4):
    area = 8.0 + 0.036 * (position - optimum) ** 2
    return [policy.fine.photometry.Star(i * 17.0, 15.0, 1000.0, area, sqrt(area), 0.5) for i in range(count)]


def tracks(optimum, count=4):
    return policy.fine.matched_tracks(*(stars(position, optimum, count) for position in policy.PROBES))


class TestMonotoneReturn(unittest.TestCase):
    def test_quadratic_rule_cannot_ask_for_reverse_after_last_probe(self):
        for optimum, expected in ((-16, -6), (-5, -5), (1, 0), (7, 7), (18, 16)):
            for metric in study.METRICS:
                self.assertEqual(policy.decide(tracks(optimum), metric).steps, expected)

    def test_unsupported_and_split_tracks_return_to_archived_command(self):
        self.assertEqual(policy.decide(tracks(5, 2), "area").reason, "unsupported")
        mixed = tracks(6, 3) + tracks(-12, 3)[:2]
        result = policy.decide(mixed, "area")
        self.assertEqual(result.reason, "split")
        self.assertEqual(result.steps, 0)

    def test_preflight_prices_all_probes_and_farthest_possible_delivery(self):
        self.assertEqual(policy.preflight([1200], 1000, 42, 51), "probe")
        self.assertEqual(policy.preflight([1200], 1000, 43, 51), "exposure_cap")
        self.assertEqual(policy.preflight([1200], 1000, 51, 60), "probe")
        self.assertEqual(policy.preflight([1200], None, 42, 51), "declined")
        self.assertEqual(policy.preflight([49900], 49971, 42, 51), "limits")
        path = [1000, 1500, 1000, 1500, 1000]
        self.assertEqual(policy.preflight(path, 1000, 42, 51), "travel_cap")

    def test_nine_probe_epochs_and_delivery_remain_forward(self):
        prefix = policy.fine.sim.Timeline(1040, policy.fine.sim.Timing(), 60, 1)

        def observe(scene, history, bias):
            self.assertEqual(history.direction, 1)
            self.assertEqual(history.applied, history.command)
            history.frames.extend(history.exposure("local", i) for i in range(3))
            return stars(history.command - 1000, -16), ["fixture"] * 3

        with patch.object(study.baseline, "observe", observe):
            sweep, results, events = study.probe(None, prefix, 1000, 0)
        self.assertEqual([event["commanded"] for event in events], [976] * 3 + [985] * 3 + [994] * 3)
        mids = [event["exposure_mid_ms"] for event in events]
        self.assertEqual(mids[1] - mids[0], 1500)
        self.assertGreater(mids[3] - mids[2], 1500)
        self.assertEqual(sweep.ms, events[-1]["readout_end_ms"])
        stopped = study.advance(sweep, 1000 + results["area"].steps)
        self.assertEqual(stopped.ms, sweep.ms)
        advanced = study.advance(sweep, 1016)
        self.assertEqual(advanced.reversals, sweep.reversals)
        self.assertEqual(advanced.applied, 1016)
        self.assertEqual(len(advanced.frames), 9)
        with self.assertRaises(ValueError):
            study.advance(sweep, 990)

    def test_forward_bias_drift_starts_after_last_probe(self):
        self.assertEqual(policy.effective(994, 1000, 7, 1), 1001)
        self.assertEqual(policy.effective(1000, 1000, 7, 1), 1009)
        self.assertEqual(policy.effective(1000, 1000, 7, -1), 1005)
        self.assertEqual(policy.effective(1016, 1000, 10, 1), 1030)


if __name__ == "__main__":
    unittest.main()
