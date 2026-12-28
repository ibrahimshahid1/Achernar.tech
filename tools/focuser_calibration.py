"""Audit an operator-recorded focuser calibration bundle offline."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import statistics
import sys
from datetime import datetime
from pathlib import Path


SCHEMA = "achernar-focuser-calibration-v2"
DIRECTIONS = {"inward": -1, "outward": 1}
FILES = {
    "scale": (
        "case cycle direction start_target start_reported start_um "
        "end_target end_reported end_um"
    ).split(),
    "reversal": "case cycle direction point target reported um".split(),
    "stability": (
        "case cycle target before_reported return_reported held_reported "
        "before_um return_um held_um hold_s"
    ).split(),
    "optical": (
        "case visit kind frame elapsed_s prior_target prior_um target reported "
        "approach um from_previous_path approach_path"
    ).split(),
}
TEMPLATE = {
    "schema": SCHEMA,
    "source": None,
    "identity": {
        "session_id": None, "started_at": None, "operator": None,
        "rig_id": None, "device_id": None, "hardware_revision": None,
        "firmware": None, "configuration_id": None, "optical_train": None,
    },
    "motion": {
        "mode": None, "position_source": None, "feedback": None,
        "positive_direction": None, "origin_verified": False, "origin_evidence": None,
        "safe_envelope_evidence": None, "stop_evidence": None,
        "clear_min": None, "clear_max": None, "operating_min": None, "operating_max": None,
        "clearance_steps": None, "max_move_steps": None, "max_run_travel_steps": None,
        "settle_ms": None,
        "arrival_tolerance_steps": None, "compensation_owner": None,
        "firmware_backlash_enabled": None, "achernar_backlash_enabled": None,
        "compensation_evidence": None, "hidden_in_steps": None, "hidden_out_steps": None,
        "temperature_compensation_off": False, "final_approach": None,
        "preload_steps": None,
    },
    "metrology": {"instrument": None, "reading_error_um": None},
    "optics": {
        "f_ratio": None, "wavelength_nm": None,
        "focal_plane_um_per_drawtube_um": None, "mapping_evidence": None,
        "reference_method": None, "reference_star_ids": [],
    },
    "criteria": {
        "max_scale_relative_span": 0.10, "max_return_fraction": 0.25,
        "max_hold_fraction": 0.25, "min_hold_s": 120,
        "max_hfr_increase_fraction": 0.10, "hfr_error_floor_px": 0.02,
        "max_optical_block_s": 900, "area_measurement_floor_fraction": 0.002,
    },
    "load_cases": [{
        "id": None, "altitude_deg": None, "temperature_start_c": None,
        "temperature_end_c": None, "load_description": None, "optical_start_target": None,
        "evidence": None,
    }],
}


class Invalid(ValueError):
    """Malformed or insufficient operator evidence."""


def require(condition, message):
    if not condition:
        raise Invalid(message)


def nonempty(value, name):
    require(
        isinstance(value, str) and value.strip()
        and value.strip().lower() not in {"unknown", "todo", "none", "tbd"},
        f"{name}: supply a recorded value",
    )
    return value


def number(value, name):
    require(type(value) in (int, float) and abs(value) <= 1e12, f"{name}: expected a finite number")
    return float(value)


def integer(value, name):
    require(type(value) is int and -(2**31) <= value < 2**31, f"{name}: expected a 32-bit integer")
    return value


def positive(value, name):
    value = number(value, name)
    require(value > 0, f"{name}: must be positive")
    return value


def choice(value, allowed, name):
    require(isinstance(value, str) and value in allowed, f"{name}: expected one of {sorted(allowed)}")
    return value


def load_json(payload):
    def object_pairs(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, f"manifest.json: duplicate field {key}")
            result[key] = value
        return result

    def reject_constant(value):
        raise Invalid(f"manifest.json: unsupported value {value}")

    return json.loads(payload, object_pairs_hook=object_pairs, parse_constant=reject_constant)


def setup(packet, mechanical_only):
    require(packet["schema"] == SCHEMA, "manifest.json: unsupported schema")
    choice(packet["source"], {"measured", "demonstration"}, "source")
    identity = packet["identity"]
    for key in TEMPLATE["identity"]:
        nonempty(identity[key], f"identity.{key}")
    stamp = datetime.fromisoformat(identity["started_at"].replace("Z", "+00:00"))
    require(stamp.utcoffset() is not None, "identity.started_at: supply an ISO 8601 time with UTC offset")

    motion = packet["motion"]
    mode = choice(motion["mode"], {"absolute", "relative"}, "motion.mode")
    origins = {"device"} if mode == "absolute" else {"emulated", "emulated_restored"}
    choice(motion["position_source"], origins, "motion.position_source")
    choice(motion["feedback"], {"open_loop", "motor_encoder", "drawtube_encoder", "unknown"}, "motion.feedback")
    direction = DIRECTIONS[choice(motion["positive_direction"], DIRECTIONS, "motion.positive_direction")]
    for key in ("origin_verified", "temperature_compensation_off"):
        require(motion[key] is True, f"motion.{key}: must be verified")
    for key in ("origin_evidence", "safe_envelope_evidence", "stop_evidence", "compensation_evidence"):
        nonempty(motion[key], f"motion.{key}")
    for key in (
        "clear_min", "clear_max", "operating_min", "operating_max", "clearance_steps",
        "max_move_steps", "max_run_travel_steps", "settle_ms", "arrival_tolerance_steps", "hidden_in_steps",
        "hidden_out_steps", "preload_steps",
    ):
        integer(motion[key], f"motion.{key}")
    lower, upper = motion["operating_min"], motion["operating_max"]
    clearance = motion["clearance_steps"]
    hidden_in, hidden_out = motion["hidden_in_steps"], motion["hidden_out_steps"]
    hidden_low, hidden_high = (hidden_in, hidden_out) if direction == 1 else (hidden_out, hidden_in)
    require(
        0 < clearance and 0 <= hidden_in and 0 <= hidden_out and lower < upper
        and motion["clear_min"] + clearance + hidden_low <= lower
        and upper + hidden_high + clearance <= motion["clear_max"],
        "motion: operating range, hidden excursions, and clearance must fit the verified clear range",
    )
    if mode == "absolute":
        require(lower >= 0, "motion: absolute operating positions must be nonnegative")
    require(0 < motion["max_move_steps"] <= upper - lower, "motion: invalid max_move_steps")
    require(motion["max_run_travel_steps"] >= motion["max_move_steps"],
            "motion: confirmed run travel budget must cover at least one move")
    require(motion["settle_ms"] > 0, "motion: a measured settle interval is required")
    require(motion["arrival_tolerance_steps"] >= 0, "motion: negative arrival tolerance")
    owner = choice(motion["compensation_owner"], {"off", "firmware", "achernar"}, "motion.compensation_owner")
    require(
        motion["firmware_backlash_enabled"] is (owner == "firmware")
        and motion["achernar_backlash_enabled"] is (owner == "achernar"),
        "motion: recorded compensation toggles disagree with the single effective owner",
    )
    require(owner != "off" or hidden_in == hidden_out == 0, "motion: compensation is off but hidden motion is declared")
    require(owner != "achernar" or hidden_in + hidden_out > 0,
            "motion: active Achernar compensation requires bounded extra raw travel")
    approach = DIRECTIONS[choice(motion["final_approach"], DIRECTIONS, "motion.final_approach")]
    require(0 < motion["preload_steps"] < upper - lower, "motion: invalid final approach preload")

    metrology = packet["metrology"]
    nonempty(metrology["instrument"], "metrology.instrument")
    error_um = positive(metrology["reading_error_um"], "metrology.reading_error_um")
    optics = packet["optics"]
    ratio = positive(optics["f_ratio"], "optics.f_ratio")
    wavelength = positive(optics["wavelength_nm"], "optics.wavelength_nm")
    mapping = positive(optics["focal_plane_um_per_drawtube_um"], "optics.focal_plane_um_per_drawtube_um")
    nonempty(optics["mapping_evidence"], "optics.mapping_evidence")
    if not mechanical_only:
        nonempty(optics["reference_method"], "optics.reference_method")
        require(isinstance(optics["reference_star_ids"], list), "optics.reference_star_ids: expected an array")
        stars = [nonempty(star, "reference star ID") for star in optics["reference_star_ids"]]
        require(len(set(stars)) == len(stars) >= 3, "optics: require a fixed list of at least three distinct stars")

    criteria = packet["criteria"]
    require(positive(criteria["area_measurement_floor_fraction"], "criteria.area_measurement_floor_fraction") >= 0.002,
            "criteria: area scatter floor must be at least 0.2%")
    for field in ("max_scale_relative_span", "max_return_fraction", "max_hold_fraction", "max_hfr_increase_fraction"):
        require(0 < positive(criteria[field], f"criteria.{field}") <= TEMPLATE["criteria"][field],
                f"criteria.{field}: exceeds the v1 limit")
    require(positive(criteria["min_hold_s"], "criteria.min_hold_s") >= TEMPLATE["criteria"]["min_hold_s"],
            "criteria: hold must be at least 120 s")
    positive(criteria["hfr_error_floor_px"], "criteria.hfr_error_floor_px")
    require(0 < positive(criteria["max_optical_block_s"], "criteria.max_optical_block_s") <= 900,
            "criteria: optical block must be at most 900 s")

    case_ids = set()
    altitudes = set()
    for case in packet["load_cases"]:
        case_id = nonempty(case["id"], "load_cases.id")
        require(case_id not in case_ids, f"duplicate load case {case_id}")
        case_ids.add(case_id)
        altitude = number(case["altitude_deg"], f"{case_id}.altitude_deg")
        require(0 <= altitude <= 90, f"{case_id}: altitude must be in [0, 90] deg")
        altitudes.add(altitude)
        if not mechanical_only:
            start = integer(case["optical_start_target"], f"{case_id}.optical_start_target")
            landed(start, start, motion, f"{case_id} optical start")
        for key in ("temperature_start_c", "temperature_end_c"):
            number(case[key], f"{case_id}.{key}")
        for key in ("load_description", "evidence"):
            nonempty(case[key], f"{case_id}.{key}")
    require(len(altitudes) >= 2, "load_cases: require at least two distinct loaded orientations")
    half_zone = 2 * (wavelength / 1000) * ratio**2 / mapping
    return case_ids, direction, approach, error_um, half_zone


def table(payload, name, cases):
    reader = csv.DictReader(io.StringIO(payload.decode("utf-8-sig")), strict=True)
    require(reader.fieldnames == FILES[name], f"{name}.csv: unexpected column names or order")
    result = {case: [] for case in sorted(cases)}
    for row in reader:
        label = f"{name}.csv line {reader.line_num}"
        require(set(row) == set(FILES[name]) and all(value and value.strip() for value in row.values()),
                f"{label}: missing or extra cell")
        case = row.pop("case")
        require(case in result, f"{label}: unknown load case {case}")
        for key, value in row.items():
            if key.endswith(("_um", "_s", "_px")) or key == "um":
                row[key] = number(float(value), f"{label}.{key}")
            elif key in {"point", "matched_stars", "target", "reported", "prior_target"} or key.endswith(("_target", "_reported")):
                row[key] = integer(int(value), f"{label}.{key}")
        result[case].append(row)
    return result


def landed(target, reported, motion, label):
    require(
        all(motion["operating_min"] <= value <= motion["operating_max"] for value in (target, reported)),
        f"{label}: position outside operating range",
    )
    require(abs(target - reported) <= motion["arrival_tolerance_steps"], f"{label}: readback missed target")


def groups(rows, key):
    result = {}
    for row in rows:
        result.setdefault(row[key], []).append(row)
    return result


def scale(rows, direction, error, motion, criteria, label):
    bounds = []
    values = []
    for name, sign in DIRECTIONS.items():
        repeats = [row for row in rows if row["direction"] == name]
        require(len({row["cycle"] for row in repeats}) == len(repeats) >= 3,
                f"{label}: require three distinct scale repeats {name}")
        for row in repeats:
            for prefix in ("start", "end"):
                landed(row[f"{prefix}_target"], row[f"{prefix}_reported"], motion, label)
            steps = sign * direction * (row["end_reported"] - row["start_reported"])
            distance = sign * (row["end_um"] - row["start_um"])
            require(steps > 0 and distance >= 40 * error,
                    f"{label}: invalid direction or scale span below 40 reading-error bounds")
            bounds.append(((distance - 2 * error) / steps, (distance + 2 * error) / steps))
            values.append(distance / steps)
    require(len(values) == len(rows), f"{label}: invalid scale direction")
    center = statistics.median(values)
    lower, upper = min(pair[0] for pair in bounds), max(pair[1] for pair in bounds)
    require((upper - lower) / center <= criteria["max_scale_relative_span"],
            f"{label}: scale bounds exceed allowed relative span")
    return center, lower, upper


def reversal(rows, direction, error, low_scale, high_scale, motion, label):
    results = {}
    for name, sign in DIRECTIONS.items():
        repeats = groups([row for row in rows if row["direction"] == name], "cycle")
        require(len(repeats) >= 3, f"{label}: require three reversals toward {name}")
        intervals = []
        for cycle, samples in repeats.items():
            item = f"{label}, {name} cycle {cycle}"
            samples = sorted(samples, key=lambda row: row["point"])
            require(len(samples) >= 6 and [row["point"] for row in samples] == list(range(len(samples))),
                    f"{item}: record preload start, baseline, and at least four reversal increments")
            for row in samples:
                landed(row["target"], row["reported"], motion, item)
            first, baseline, *after = samples
            preload = sign * direction * (first["reported"] - baseline["reported"])
            require(preload >= motion["preload_steps"] and sign * (first["um"] - baseline["um"]) > 2 * error,
                    f"{item}: opposite-side preload did not travel")
            steps = [sign * direction * (row["reported"] - baseline["reported"]) for row in after]
            targets = [sign * direction * (row["target"] - baseline["target"]) for row in after]
            distance = [sign * (row["um"] - baseline["um"]) for row in after]
            require(all(0 < b - a <= motion["max_move_steps"]
                        for seq in (steps, targets) for a, b in zip([0] + seq, seq)),
                    f"{item}: reversal steps must be monotone and within the per-move limit")
            require(all(b - a >= -2 * error for a, b in zip([0.0] + distance, distance)),
                    f"{item}: drawtube reversed during a monotone command")
            lower = []
            upper = []
            for i in range(len(steps) - 3, len(steps)):
                require(distance[i] > 2 * error, f"{item}: engaged drawtube tail is unresolved")
                lower.append(steps[i] - (distance[i] + 2 * error) / low_scale)
                upper.append(steps[i] - (distance[i] - 2 * error) / high_scale)
            tail_step = steps[-1] - steps[-3]
            tail_travel = distance[-1] - distance[-3]
            require(tail_travel > 2 * error and tail_travel + 2 * error >= tail_step * low_scale
                    and tail_travel - 2 * error <= tail_step * high_scale,
                    f"{item}: engaged tail slope disagrees with independent scale")
            require(max(lower) <= min(upper), f"{item}: direction tail does not share a lost-motion intercept")
            lo, hi = min(lower), max(upper)
            if motion["compensation_owner"] == "off":
                require(hi >= 0, f"{item}: apparent negative raw backlash, inspect slip or axis mapping")
                lo = max(0, lo)
            intervals.append({"cycle": cycle, "bounds_steps": [lo, hi]})
        bounds = [min(row["bounds_steps"][0] for row in intervals), max(row["bounds_steps"][1] for row in intervals)]
        results[name] = {"bounds_steps": bounds, "cycles": intervals}
    require(all(row["direction"] in DIRECTIONS for row in rows), f"{label}: invalid reversal direction")
    return results


def stability(rows, error, motion, criteria, half_zone, label):
    require(len({row["cycle"] for row in rows}) == len(rows) >= 3,
            f"{label}: require three distinct return-and-hold cycles")
    returned, held = [], []
    for row in rows:
        for prefix in ("before", "return", "held"):
            landed(row["target"], row[f"{prefix}_reported"], motion, label)
        require(row["hold_s"] >= criteria["min_hold_s"], f"{label}: hold below required duration")
        returned.append(abs(row["return_um"] - row["before_um"]) + 2 * error)
        held.append(abs(row["held_um"] - row["return_um"]) + 2 * error)
    require(max(returned) <= criteria["max_return_fraction"] * half_zone,
            f"{label}: return scatter exceeds its half-zone budget")
    require(max(held) <= criteria["max_hold_fraction"] * half_zone,
            f"{label}: position creeps beyond its half-zone budget")
    return max(returned), max(held)


def recorded_path(value, start, end, motion, label, direction=None):
    if value == "direct":
        positions = [end] if start != end else []
    else:
        positions = [integer(int(stop), label) for stop in value.split()]
        require(positions and positions[-1] == end, f"{label}: path must end at the recorded target")
    steps = list(zip([start] + positions, positions))
    for a, b in steps:
        landed(b, b, motion, label)
        require(0 < abs(b - a) <= motion["max_move_steps"], f"{label}: command exceeds per-move limit")
        require(direction is None or direction * (b - a) > 0, f"{label}: final approach path reversed")
    lower = sum(abs(b - a) for a, b in steps)
    allowance = len(steps) * 2 * (motion["hidden_in_steps"] + motion["hidden_out_steps"])
    return lower, allowance


def area_ratio(visit, best):
    bounds = []
    for star, (low, center, high) in visit["star_area"].items():
        best_low, best_center, best_high = best["star_area"][star]
        bounds.append((low / best_high, center / best_center, high / best_low))
    return [statistics.median(values) for values in zip(*bounds)]


def optical(rows, direction, approach, error, motion, optics, criteria, half_zone, scale_upper,
            hold_bound, label, first_target):
    times = [row["elapsed_s"] for row in rows]
    require(times and times[0] >= 0 and all(a < b for a, b in zip(times, times[1:])),
            f"{label}: frames must be in capture order with strictly increasing elapsed time")
    require(times[-1] - times[0] <= criteria["max_optical_block_s"], f"{label}: optical block took too long")
    visits = []
    previous_target = first_target
    travel = 0
    allowance = 0
    for name, frames in groups(rows, "visit").items():
        first, last = frames[0], frames[-1]
        item = f"{label}, visit {name}"
        require(len(frames) >= 3, f"{item}: require three distinct frames")
        require(sum(first["elapsed_s"] <= time <= last["elapsed_s"] for time in times) == len(frames),
                f"{item}: visit frames must be contiguous")
        kind = choice(first["kind"], {"anchor", "scan", "landing"}, item)
        target, prior = first["target"], first["prior_target"]
        require(motion["operating_min"] <= prior <= motion["operating_max"] and prior != target,
                f"{item}: prior approach point is out of range or identical to target")
        visit_direction = DIRECTIONS[choice(first["approach"], DIRECTIONS, item)]
        require(visit_direction == approach and direction * approach * (target - prior) >= motion["preload_steps"],
                f"{item}: final physical approach or command-side preload was insufficient")
        for value, start, end, sign in (
            (first["from_previous_path"], previous_target, prior, None),
            (first["approach_path"], prior, target, direction * approach),
        ):
            distance, hidden = recorded_path(value, start, end, motion, item, sign)
            travel += distance
            allowance += hidden
        require(travel + allowance <= motion["max_run_travel_steps"],
                f"{item}: optical route with compensation allowance exceeds cumulative travel budget")
        previous_target = target
        for frame in frames:
            require(all(frame[key] == first[key] for key in (
                "kind", "target", "prior_target", "prior_um", "approach", "from_previous_path", "approach_path",
            )),
                    f"{item}: frames disagree about the visit")
            landed(target, frame["reported"], motion, item)

        positions = [frame["um"] for frame in frames]
        require(all(approach * (position - first["prior_um"]) > 2 * error for position in positions),
                f"{item}: independent drawtube readings do not support the approach direction")
        require(max(positions) - min(positions) <= 2 * error,
                f"{item}: drawtube shifted across exposures")
        widths = [
            statistics.median(data["hfr_px"] for data in frame["stars"].values())
            for frame in frames
        ]
        star_area = {}
        for star in optics["reference_star_ids"]:
            areas = [frame["stars"][star]["area_px2"] for frame in frames]
            center = statistics.median(areas)
            floor = center * criteria["area_measurement_floor_fraction"]
            star_area[star] = (min(min(areas), center - floor), center, max(max(areas), center + floor))
            require(star_area[star][0] > 0, f"{item}: unresolved stellar area")
        median = statistics.median(widths)
        scatter = max(criteria["hfr_error_floor_px"], *(abs(value - median) for value in widths))
        visits.append({
            "visit": name, "kind": kind, "target": target,
            "um": statistics.median(positions), "hfr_px": median,
            "hfr_low_px": median - scatter, "hfr_high_px": median + scatter, "star_area": star_area,
            "median_area_px2": statistics.median(bounds[1] for bounds in star_area.values()),
        })

    anchors = [visit for visit in visits if visit["kind"] == "anchor"]
    require(len(anchors) == 2 and anchors[0] == visits[0] and anchors[1] == visits[-1],
            f"{label}: bracket the block with two anchor visits")
    landing = [visit for visit in visits if visit["kind"] == "landing"]
    scan = [visit for visit in visits if visit["kind"] == "scan"]
    require(len(landing) >= 3 and visits[1:-1] == scan + landing,
            f"{label}: collect at least three separate landing visits after the scan")
    require(len({visit["target"] for visit in scan}) == len(scan) >= 5,
            f"{label}: scan at least five distinct target positions")
    require(len({visit["target"] for visit in anchors + landing}) == 1,
            f"{label}: anchor and landing visits must return to the same target")
    ordered = sorted(scan, key=lambda visit: visit["um"])
    require(all(b["um"] - a["um"] > 2 * error for a, b in zip(ordered, ordered[1:])),
            f"{label}: physical scan points are indistinguishable at instrument precision")
    best = min(ordered, key=lambda visit: visit["hfr_px"])
    index = ordered.index(best)
    require(
        0 < index < len(ordered) - 1,
        f"{label}: independent HFR minimum must lie inside the physical scan",
    )
    tolerance = criteria["max_hfr_increase_fraction"]
    best_low = best["hfr_low_px"]
    require(best_low > 0, f"{label}: reference HFR is unresolved")
    hfr_limit = best_low * (1 + tolerance)
    require(all(visit["hfr_low_px"] > best["hfr_high_px"] * (1 + tolerance)
                for visit in (ordered[0], ordered[-1])),
            f"{label}: both scan wings must clearly exceed the best independent HFR")
    for wing in (ordered[:index + 1], ordered[index:][::-1]):
        require(all(a["hfr_high_px"] >= b["hfr_low_px"] for a, b in zip(wing, wing[1:])),
                f"{label}: independent HFR shows a significant secondary minimum or seeing trend")

    anchor_shift = abs(anchors[0]["um"] - anchors[1]["um"]) + 2 * error
    anchor_width = max(visit["hfr_high_px"] for visit in anchors)
    anchor_width_low = min(visit["hfr_low_px"] for visit in anchors)
    require(anchor_width_low > 0 and anchor_width <= anchor_width_low * (1 + tolerance),
            f"{label}: independent anchor widths drifted or changed beyond frame scatter")
    require(anchor_shift <= criteria["max_hold_fraction"] * half_zone,
            f"{label}: independent anchor positions drifted")
    bracket = (ordered[index - 1]["um"], ordered[index + 1]["um"])
    worst_landing_width = max(visit["hfr_high_px"] for visit in anchors + landing)
    require(worst_landing_width <= hfr_limit, f"{label}: anchored or repeated landing misses independent HFR limit")
    landing_error = max(abs(visit["um"] - bound) for visit in landing + anchors for bound in bracket)
    conservative_error = landing_error + 2 * error + max(hold_bound, anchor_shift) + scale_upper / 2
    require(conservative_error <= half_zone,
            f"{label}: physical landing, scan spacing, drift, and quantization exhaust the half-zone")
    best_area = min(ordered, key=lambda visit: visit["median_area_px2"])
    require(best_area not in (ordered[0], ordered[-1]),
            f"{label}: empirical stellar area minimum lies at a scan boundary")
    quality = []
    for visit in [anchors[0], *landing, anchors[1]]:
        low, center, high = area_ratio(visit, best_area)
        status = "within_limit" if high <= 1.05 else "outside_limit" if low > 1.05 else "ambiguous"
        require(status == "within_limit",
                f"{label}, visit {visit['visit']}: stellar area {status} at +5% "
                f"(observed median ratio {center:.4f}, scatter envelope {low:.4f}–{high:.4f})")
        quality.append({"visit": visit["visit"], "matched_star_area_ratio": center, "observed_bounds": [low, high]})
    return {
        "independent_best": best, "empirical_best_area_visit": best_area,
        "area_ratio_limit": 1.05, "landed_area_quality": quality,
        "recorded_logical_travel_steps": travel, "hidden_travel_allowance_steps": allowance,
        "sampled_minimum_bracket_um": list(bracket),
        "worst_landing_hfr_px": worst_landing_width,
        "landing_hfr_limit_px": hfr_limit,
        "anchor_shift_upper_um": anchor_shift,
        "physical_landing_error_upper_um": conservative_error,
        "landings": landing,
    }


def verify(directory, mechanical_only=False):
    """Return a review receipt. Any parse or acceptance failure stops the gate."""
    names = ["manifest.json"] + [
        f"{name}.csv" for name in FILES if name != "optical" or not mechanical_only
    ]
    inputs = {name: (directory / name).read_bytes() for name in names}
    if not mechanical_only:
        inputs["optical-images.json"] = (directory / "optical-images.json").read_bytes()
    packet = load_json(inputs["manifest.json"])
    cases, direction, approach, error, half_zone = setup(packet, mechanical_only)
    measurements = {
        name: table(inputs[f"{name}.csv"], name, cases)
        for name in FILES if f"{name}.csv" in inputs
    }
    star_evidence = None
    if "optical" in measurements:
        if __package__:
            from .focuser_stars import reduce
        else:
            from focuser_stars import reduce

        exposures = [row for rows in measurements["optical"].values() for row in rows]
        ids = [row["frame"] for row in exposures]
        require(len(set(ids)) == len(ids), "optical.csv: a frame ID was reused")
        star_evidence = reduce(directory / "optical-images.json")
        require(star_evidence["source"] == packet["source"], "image and calibration sources disagree")
        require(star_evidence["recipe_sha256"] == hashlib.sha256(inputs["optical-images.json"]).hexdigest(),
                "optical image recipe changed during reduction")
        frames = star_evidence["frames"]
        require(set(ids) == set(frames), "optical rows and image recipe have different frame IDs")
        stars = set(packet["optics"]["reference_star_ids"])
        for row in exposures:
            measured = frames[row["frame"]]["stars"]
            require(set(measured) == stars, f"{row['frame']}: reduced reference stars do not match fixed catalog")
            row["stars"] = measured
    motion, criteria, optics = packet["motion"], packet["criteria"], packet["optics"]
    reports = {}
    conditions = {item["id"]: item for item in packet["load_cases"]}
    for case in sorted(cases):
        center, lo, hi = scale(measurements["scale"][case], direction, error, motion, criteria, f"{case} scale")
        require(hi / 2 + 2 * error < half_zone, f"{case}: step quantization and reading error exceed half-zone")
        require(motion["arrival_tolerance_steps"] * hi <= criteria["max_return_fraction"] * half_zone,
                f"{case}: readback tolerance exceeds the return budget")
        reversals = reversal(measurements["reversal"][case], direction, error, lo, hi, motion, f"{case} reversal")
        return_bound, hold_bound = stability(
            measurements["stability"][case], error, motion, criteria, half_zone, f"{case} stability",
        )
        lost_upper = max(abs(bound) for entry in reversals.values() for bound in entry["bounds_steps"])
        min_preload = math.floor(lost_upper) + 1
        case_report = {
            "um_per_step": center, "steps_per_um": 1 / center,
            "um_per_step_bounds": [lo, hi], "steps_per_um_bounds": [1 / hi, 1 / lo],
            "reversal_kind": "raw_lost_motion" if motion["compensation_owner"] == "off" else "operating_residual",
            "reversal": reversals,
            "minimum_preload_from_sampled_reversals_steps": min_preload,
            "return_error_upper_um": return_bound, "hold_drift_upper_um": hold_bound,
        }
        if not mechanical_only:
            require(motion["preload_steps"] >= min_preload,
                    f"{case}: final approach preload does not exceed observed reversal bounds")
            case_report["optical"] = optical(
                measurements["optical"][case], direction, approach, error, motion, optics, criteria,
                half_zone, hi, hold_bound, f"{case} optical", conditions[case]["optical_start_target"],
            )
        reports[case] = case_report
    review_ready = not mechanical_only and packet["source"] == "measured" and direction == 1
    if mechanical_only:
        status = "mechanical_evidence_review_only"
    elif packet["source"] == "demonstration":
        status = "demonstration_only"
    elif direction != 1:
        status = "direction_mapping_review_required"
    else:
        status = "evidence_passed_for_supervised_trial_review"
    return {
        "schema": SCHEMA, "status": status, "ready_for_supervised_trial_review": review_ready,
        "source": packet["source"], "identity": packet["identity"], "motion_review": motion,
        "load_cases": packet["load_cases"], "criteria": criteria,
        "drawtube_half_zone_um": half_zone, "cases": reports, "stellar_reduction": star_evidence,
        "validator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "input_sha256": {name: hashlib.sha256(payload).hexdigest() for name, payload in inputs.items()},
    }


def init(directory):
    if __package__:
        from .focuser_stars import RECIPE
    else:
        from focuser_stars import RECIPE

    directory.mkdir()
    (directory / "optical-images.json").write_text(json.dumps(RECIPE, indent=2) + "\n", encoding="utf-8")
    (directory / "manifest.json").write_text(json.dumps(TEMPLATE, indent=2) + "\n", encoding="utf-8")
    for name, columns in FILES.items():
        (directory / f"{name}.csv").write_text(",".join(columns) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    scaffold = sub.add_parser("init", help="create a blank evidence bundle in a new directory")
    scaffold.add_argument("directory", type=Path)
    check = sub.add_parser("verify", help="emit an offline JSON review receipt")
    check.add_argument("directory", type=Path)
    check.add_argument("--mechanical-only", action="store_true", help="review scale, reversal and stability evidence")
    check.add_argument("--output", type=Path, help="write the receipt to a new file instead of stdout")
    args = parser.parse_args()
    try:
        if args.operation == "init":
            init(args.directory)
        else:
            receipt = json.dumps(verify(args.directory, args.mechanical_only), indent=2, allow_nan=False) + "\n"
            if args.output is None:
                sys.stdout.write(receipt)
            else:
                with args.output.open("x", encoding="utf-8") as output:
                    output.write(receipt)
    except (OSError, UnicodeError, csv.Error, ValueError, TypeError, KeyError, AttributeError, ImportError, OverflowError) as exc:
        print(f"Calibration blocked: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
