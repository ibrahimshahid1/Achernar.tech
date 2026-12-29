"""Summarize an operator-recorded loaded focuser return comparison offline."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import statistics
import sys
from pathlib import Path

if __package__:
    from . import focuser_calibration as cal
else:
    import focuser_calibration as cal


SCHEMA = "achernar-focuser-return-v1"
ROUTES = ("direct", "reseat")
TEMPLATE = {
    "schema": SCHEMA,
    "source": None,
    "session_id": None,
    "rig_id": None,
    "device_id": None,
    "configuration_id": None,
    "compensation_owner": None,
    "target_steps": None,
    "settle_s": None,
    "instrument": None,
    "reading_error_um": None,
    "load_cases": [{"id": None, "altitude_deg": None, "load_description": None}],
}
COLUMNS = [
    "case",
    "direction",
    "pair",
    "route",
    "landed_at",
    "reported_steps",
    "landed_um",
    "trace_id",
    "probe_center_at",
    "probe_center_reported_steps",
    "probe_center_um",
]


def init(directory):
    directory.mkdir()
    (directory / "manifest.json").write_text(json.dumps(TEMPLATE, indent=2) + "\n", encoding="utf-8")
    (directory / "returns.csv").write_text(",".join(COLUMNS) + "\n", encoding="utf-8")


def setup(packet):
    cal.require(packet["schema"] == SCHEMA, "manifest.json: unsupported return schema")
    cal.choice(packet["source"], ("measured", "demonstration"), "source")
    for key in ("session_id", "rig_id", "device_id", "configuration_id", "instrument"):
        cal.nonempty(packet[key], key)
    cal.choice(packet["compensation_owner"], ("off", "firmware", "achernar"), "compensation_owner")
    cal.integer(packet["target_steps"], "target_steps")
    cal.positive(packet["settle_s"], "settle_s")
    cal.positive(packet["reading_error_um"], "reading_error_um")
    cases = {}
    for item in packet["load_cases"]:
        case = cal.nonempty(item["id"], "load_cases.id")
        cal.require(case not in cases, f"duplicate load case {case}")
        altitude = cal.number(item["altitude_deg"], f"{case}.altitude_deg")
        cal.require(0 <= altitude <= 90, f"{case}: altitude must be in [0, 90] deg")
        cal.nonempty(item["load_description"], f"{case}.load_description")
        cases[case] = item
    cal.require(cases, "declare at least one loaded condition")
    return cases


def calibration_scales(receipt, packet, cases):
    cal.require(receipt["schema"] == cal.SCHEMA, "expected a focuser calibration v3 receipt")
    cal.require(receipt["source"] == packet["source"], "calibration and return sources disagree")
    for key in ("rig_id", "device_id", "configuration_id"):
        cal.require(receipt["identity"][key] == packet[key], f"calibration {key} does not match")
    motion = receipt["motion_review"]
    cal.require(
        motion["compensation_owner"] == packet["compensation_owner"],
        "calibration compensation owner does not match",
    )
    cal.require(
        motion["operating_min"] <= packet["target_steps"] <= motion["operating_max"],
        "target outside calibration operating interval",
    )
    cal.require(
        packet["settle_s"] >= motion["settle_ms"] / 1000,
        "worksheet settle time is shorter than the calibrated interval",
    )
    conditions = {item["id"]: item for item in receipt["load_cases"]}
    scales = {}
    for name, case in cases.items():
        other = conditions.get(name, {})
        for key in ("altitude_deg", "load_description"):
            cal.require(case[key] == other.get(key), f"{name}: calibration {key} does not match")
        report = receipt["cases"][name]
        center = cal.positive(report["um_per_step"], f"{name}.um_per_step")
        low, high = (cal.positive(x, f"{name}.um_per_step_bounds") for x in report["um_per_step_bounds"])
        cal.require(low <= center <= high, f"{name}: scale estimate lies outside its bounds")
        scales[name] = (center, low, high)
    return scales


def observations(payload, packet, cases):
    table = csv.DictReader(io.StringIO(payload.decode("utf-8-sig"), newline=""), strict=True)
    cal.require(table.fieldnames == COLUMNS, "returns.csv: use the template headers in order")
    groups = {}
    traces = set()
    previous = None
    for row in table:
        line = f"returns.csv:{table.line_num}"
        cal.require(
            None not in row and all(value is not None for value in row.values()),
            f"{line}: wrong number of columns",
        )
        case = cal.choice(row["case"], cases, f"{line} case")
        direction = cal.choice(row["direction"], cal.DIRECTIONS, f"{line} direction")
        pair = cal.nonempty(row["pair"], f"{line} pair")
        route = cal.choice(row["route"], ROUTES, f"{line} route")
        stamp = cal.timestamp(row["landed_at"], f"{line} landed_at")
        cal.require(previous is None or previous < stamp, f"{line}: landings must be in time order")
        trace = cal.nonempty(row["trace_id"], f"{line} trace_id")
        cal.require(trace not in traces, f"{line}: duplicate attempt trace_id {trace}")
        traces.add(trace)
        reported = int(row["reported_steps"])
        cal.require(reported == packet["target_steps"], f"{line}: landing readback differs from fixed target")
        row["reported_steps"] = reported
        row["landed_um"] = cal.number(float(row["landed_um"]), f"{line} landed_um")
        if route == "reseat":
            probe = cal.timestamp(row["probe_center_at"], f"{line} probe_center_at")
            cal.require(
                probe < stamp and (previous is None or previous < probe),
                f"{line}: probe center must be within this attempt before landing",
            )
            cal.require(
                (stamp - probe).total_seconds() >= packet["settle_s"],
                f"{line}: elapsed time cannot accommodate settling after the probe",
            )
            probe_reported = int(row["probe_center_reported_steps"])
            cal.require(
                probe_reported == packet["target_steps"], f"{line}: probe readback differs from fixed target"
            )
            row["probe_center_reported_steps"] = probe_reported
            row["probe_center_um"] = cal.number(float(row["probe_center_um"]), f"{line} probe_center_um")
        else:
            cal.require(
                not any(row[key].strip() for key in COLUMNS[-3:]),
                f"{line}: probe fields belong only to the reseat route",
            )
            row.update(dict.fromkeys(COLUMNS[-3:]))
        attempts = groups.setdefault((case, direction), {}).setdefault(pair, {})
        cal.require(route not in attempts, f"{line}: duplicate {route} attempt for pair {pair}")
        attempts[route] = row
        previous = stamp
    cal.require({case for case, _ in groups} == set(cases), "returns.csv: a declared load case has no trials")
    return groups


def measurement(value, bounds, scale):
    result = {"um": value, "um_bounds": bounds}
    if scale is not None:
        center, low, high = scale
        corners = [end / rate for end in bounds for rate in (low, high)]
        result.update(steps=value / center, steps_bounds=[min(corners), max(corners)])
    return result


def centered(value, error, scale):
    return measurement(value, [value - error, value + error], scale)


def spread(values, difference_error, scale):
    span = max(values) - min(values)
    deviation = statistics.stdev(values)
    result = {
        "sample_sd_um": deviation,
        "peak_to_peak": measurement(span, [max(0, span - difference_error), span + difference_error], scale),
    }
    if scale is not None:
        result["sample_sd_steps"] = deviation / scale[0]
    return result


def comparison(attempts, error, scale, label):
    difference_error = 2 * error
    pairs = []
    for pair, arms in attempts.items():
        cal.require(
            set(arms) == set(ROUTES), f"{label} pair {pair}: requires one direct and one reseat attempt"
        )
        direct, reseat = (arms[route] for route in ROUTES)
        landed = reseat["landed_um"]
        pairs.append(
            {
                "pair": pair,
                "route_order": list(arms),
                "direct": direct,
                "reseat": reseat,
                "reseat_minus_direct": centered(landed - direct["landed_um"], difference_error, scale),
                "reseat_minus_probe_center": centered(
                    landed - reseat["probe_center_um"], difference_error, scale
                ),
            }
        )
    result = {"pair_count": len(pairs), "pairs": pairs}
    for route in ROUTES:
        values = [pair[route]["landed_um"] for pair in pairs]
        median = statistics.median(values)
        result[route] = {
            "median_position": centered(median, error, None),
            **spread(values, difference_error, scale),
        }
    for key in ("reseat_minus_direct", "reseat_minus_probe_center"):
        values = [pair[key]["um"] for pair in pairs]
        worst = max(abs(value) for value in values)
        result[key] = {
            "median": centered(statistics.median(values), difference_error, scale),
            "max_abs": measurement(
                worst, [max(0, worst - difference_error), worst + difference_error], scale
            ),
            **spread(values, 2 * difference_error, scale),
        }
    return result


def summarize(directory, calibration=None):
    inputs = {name: (directory / name).read_bytes() for name in ("manifest.json", "returns.csv")}
    packet = cal.load_json(inputs["manifest.json"])
    cases = setup(packet)
    scales = {}
    if calibration is not None:
        inputs["calibration_receipt"] = calibration.read_bytes()
        scales = calibration_scales(cal.load_json(inputs["calibration_receipt"]), packet, cases)
    reports = {case: {} for case in cases}
    for (case, direction), pairs in observations(inputs["returns.csv"], packet, cases).items():
        label = f"{case} {direction}"
        cal.require(len(pairs) >= 3, f"{label}: record at least three paired trials")
        reports[case][direction] = comparison(pairs, packet["reading_error_um"], scales.get(case), label)
    return {
        "schema": SCHEMA,
        "status": "demonstration_only"
        if packet["source"] == "demonstration"
        else "mechanical_comparison_only",
        "positive_displacement": "outward",
        "manifest": packet,
        "calibration_scales": {
            case: {"um_per_step": center, "um_per_step_bounds": [low, high]}
            for case, (center, low, high) in scales.items()
        },
        "cases": reports,
        "input_sha256": {name: hashlib.sha256(payload).hexdigest() for name, payload in inputs.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    scaffold = commands.add_parser("init", help="create a blank worksheet in a new directory")
    scaffold.add_argument("directory", type=Path)
    summary = commands.add_parser("summarize", help="compare recorded loaded returns")
    summary.add_argument("directory", type=Path)
    summary.add_argument("--calibration", type=Path, help="matching local focuser calibration v3 receipt")
    summary.add_argument("--output", type=Path, help="write to a new JSON file instead of stdout")
    args = parser.parse_args()
    try:
        if args.command == "init":
            init(args.directory)
        else:
            payload = (
                json.dumps(summarize(args.directory, args.calibration), indent=2, allow_nan=False) + "\n"
            )
            if args.output is None:
                sys.stdout.write(payload)
            else:
                with args.output.open("x", encoding="utf-8") as output:
                    output.write(payload)
    except (OSError, ValueError, csv.Error, TypeError, KeyError, AttributeError) as exc:
        print(f"Return comparison blocked: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
