"""Rescore frozen local returns over a bounded additive seating discrepancy."""

from __future__ import annotations

from . import fine_return_study as fine

CAP = 51
METRIC = "area"
PROBE_BIASES = fine.OFFSETS
BIAS_ENVELOPES = (5, 10)
SEAT_RADII = tuple(range(6))
SEAT_CHANGES = tuple(range(-SEAT_RADII[-1], SEAT_RADII[-1] + 1))
ARMS = (METRIC, "unadjusted")


def grade_return(row, motion, probe_bias, seat_change):
    """Change only the effective final seat, after the archived decision."""
    if probe_bias not in PROBE_BIASES or seat_change not in SEAT_CHANGES:
        raise ValueError("Undeclared residual condition")
    applied = motion["last"] + probe_bias + seat_change
    if not 0 <= applied <= 50000:
        raise ValueError("Effective seat outside the modeled position limits")
    return fine.score(row, motion["elapsed_ms"], applied)


def outcomes(row, bias, change):
    trial = row["trials"][str(bias)]
    direct = trial["direct"] is not None and trial["direct"]["passed"]
    if not row["probed"]:
        return direct, direct, direct
    case = trial["returns"][str(change)]
    return direct, case[METRIC]["passed"], case["unadjusted"]["passed"]


def _paired(cases):
    rows = [
        {"baseline": direct, "passed": area, "unadjusted": unadjusted} for direct, area, unadjusted in cases
    ]
    return {control: fine.paired(rows, control) for control in ("baseline", "unadjusted")}


def envelopes(rows):
    """Intersect outcomes by visit over the entire sampled bias-change product."""
    report = {}
    for magnitude in BIAS_ENVELOPES:
        biases = [bias for bias in PROBE_BIASES if abs(bias) <= magnitude]
        by_radius = {}
        for radius in SEAT_RADII:
            changes = [change for change in SEAT_CHANGES if abs(change) <= radius]
            conditions = [(bias, change) for bias in biases for change in changes]
            cells = [[outcomes(row, bias, change) for row in rows] for bias, change in conditions]
            robust = [
                tuple(all(values) for values in zip(*visit, strict=True))
                for visit in zip(*cells, strict=True)
            ]
            robust_scores = _paired(robust)
            cell_scores = [_paired(cell) for cell in cells]
            worst_common = {}
            for control in ("baseline", "unadjusted"):
                worst = min(
                    range(len(cells)),
                    key=lambda i: cell_scores[i][control]["gains"] - cell_scores[i][control]["losses"],
                )
                score = cell_scores[worst][control]
                bias, change = conditions[worst]
                worst_common[control] = dict(
                    probe_bias=bias, seat_change=change, advantage=score["gains"] - score["losses"], **score
                )
            by_radius[radius] = {
                "combinations": len(conditions),
                "robust_by_visit": robust_scores,
                "worst_common_condition": worst_common,
            }

        def largest_positive(control, results=by_radius):
            qualifying = [
                radius
                for radius, item in results.items()
                if item["robust_by_visit"][control]["gains"] > item["robust_by_visit"][control]["losses"]
            ]
            return max(qualifying, default=None)

        report[magnitude] = {
            "by_radius": by_radius,
            "largest_radius_with_advantage": {
                control: largest_positive(control) for control in ("baseline", "unadjusted")
            },
        }
    return report
