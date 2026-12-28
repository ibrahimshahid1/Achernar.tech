"""Focused controls for the frozen seating-repeatability sensitivity replay."""

import unittest
from unittest.mock import patch

from ml.eval.bge import return_repeatability as study
from ml.eval.bge import return_repeatability_study as replay


def visit(direct, *, failures=(), unadjusted=False, probed=True):
    trials = {}
    for bias in study.PROBE_BIASES:
        trials[str(bias)] = {"direct": {"passed": direct}}
        if probed:
            trials[str(bias)]["returns"] = {
                str(change): {
                    "area": {"passed": (bias, change) not in failures},
                    "unadjusted": {"passed": unadjusted},
                }
                for change in study.SEAT_CHANGES
            }
    return {"probed": probed, "trials": trials}


class TestReturnRepeatability(unittest.TestCase):
    def test_robust_radius_checks_crossed_interior_conditions(self):
        rows = [visit(True, probed=False), visit(False, failures={(5, -2)})]
        result = study.envelopes(rows)
        self.assertEqual(result[5]["largest_radius_with_advantage"]["baseline"], 1)
        self.assertEqual(result[10]["largest_radius_with_advantage"]["baseline"], 1)
        failed = result[5]["by_radius"][2]["robust_by_visit"]["baseline"]
        self.assertEqual(
            (failed["passed"], failed["baseline"], failed["gains"], failed["losses"]), (1, 1, 0, 0)
        )

    def test_visitwise_envelope_differs_from_a_common_change(self):
        rows = [visit(False, failures={(5, -1)}), visit(False, failures={(-5, 1)})]
        at_one = study.envelopes(rows)[5]["by_radius"][1]
        self.assertEqual(at_one["robust_by_visit"]["baseline"]["passed"], 0)
        self.assertEqual(at_one["worst_common_condition"]["baseline"]["passed"], 1)

    def test_refusals_and_no_probe_fallback_are_unchanged(self):
        unprobed = visit(True, probed=False)
        decline = {"probed": False, "trials": {str(bias): {"direct": None} for bias in study.PROBE_BIASES}}
        for change in study.SEAT_CHANGES:
            self.assertEqual(study.outcomes(unprobed, 5, change), (True, True, True))
            self.assertEqual(study.outcomes(decline, 5, change), (False, False, False))

    def test_rescore_uses_frozen_command_and_actual_arrival(self):
        row = {"seed": 17, "field": "compact_gaussian"}
        motion = {"last": 10010, "elapsed_ms": 10042}
        with patch.object(study.fine, "score", return_value={"passed": True}) as score:
            result = study.grade_return(row, motion, -10, -5)
        self.assertEqual(result, {"passed": True})
        score.assert_called_once_with(row, 10042, 9995)
        self.assertEqual(motion, {"last": 10010, "elapsed_ms": 10042})
        with self.assertRaises(ValueError):
            study.grade_return(row, {"last": 49998, "elapsed_ms": 10042}, 10, 5)

    def test_unadjusted_and_corrected_routes_keep_their_own_time(self):
        prefix = study.fine.fine.sim.Timeline(1030, study.fine.fine.sim.Timing(), 60, 1)
        target = 1000
        commands = [
            target - study.fine.fine.STEP - study.fine.fine.MARGIN,
            *(target + offset for offset in study.fine.fine.PROBES),
        ]
        sweep = replay._approach(prefix, target, commands)
        self.assertEqual(len(sweep.frames), 9)
        self.assertEqual(sweep.direction, 1)
        self.assertEqual(sweep.applied, target + study.fine.fine.STEP)
        adjusted = study.fine.loaded(sweep, target + 6)
        unadjusted = study.fine.loaded(sweep, target)
        self.assertEqual(adjusted.reversals, unadjusted.reversals)
        self.assertNotEqual(adjusted.ms, unadjusted.ms)


if __name__ == "__main__":
    unittest.main()
