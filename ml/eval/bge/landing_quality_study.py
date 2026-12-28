"""Paired confirmation-image feasibility on the strict development bank."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import asdict
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np

from . import bridge
from . import landing_quality as quality
from . import reserve_focus_validation as validation
from . import reserve_tolerance as tolerance

PROFILES = validation.profiles
SIM = validation.sim
ARMS = tolerance.ARMS
RESIDUALS = (-10, -5, 0, 5, 10)
ARCHIVE_DIGESTS = {
    "strict-results/validation.jsonl": tolerance.STRICT_DATA,
    "regenerated-inputs/manifest.json": "8a8ac773158fff6139c86ae084147cc29988f46a9e0ac3be2f7d2e97a7a82ae2",
    "verified-detector/widths.json": "ad20e67f41b6a8fa97da5a4d6a6ef0fd47c0ddf029e188829a2c8388a2d847d3",
    "tolerance.jsonl": "840f154dadfe57411bc872606a0e4fabf8f4c82d435a087ed2c39bada23b7e58",
}
NOISE_GAIN = PROFILES.GAIN
MAX_CALIBRATION_GOOD_FLAGS = 0.05


def _key(row):
    return row["seed"], row["field"], row["offset"]


def _read_records(path):
    with path.open() as stream:
        values = [json.loads(line) for line in stream]
    by_key = {_key(row): row for row in values}
    expected = set(product(validation.SEEDS, SIM.scenes.FAMILIES, validation.OFFSETS))
    if by_key.keys() != expected or len(by_key) != len(values):
        raise ValueError(f"Incomplete or duplicated case inventory in {path}")
    return by_key


def _inputs(archive, signed):
    input_files = {name: archive / name for name in ARCHIVE_DIGESTS if name != "tolerance.jsonl"}
    input_files["tolerance.jsonl"] = signed / "tolerance.jsonl"
    if {name: PROFILES.sha(path) for name, path in input_files.items()} != ARCHIVE_DIGESTS:
        raise ValueError("Unexpected strict archive, frame inventory, detector widths or tolerance scores")
    publication = PROFILES.load(archive / "strict-results" / "summary.json")
    if publication["sources"] != validation.frozen_sources():
        raise ValueError("The current profile and trajectory renderer differ from the strict archive")
    measured = PROFILES.load(input_files["verified-detector/widths.json"])
    if measured["binary_sha256"] != validation.BINARY_SHA256:
        raise ValueError("Unexpected validation detector identity")
    manifest = input_files["regenerated-inputs/manifest.json"]
    cases = {case["id"]: case for case in bridge.read_manifest(manifest)["cases"]}
    if cases.keys() != measured["widths"].keys():
        raise ValueError("The verified Rust measurements and image inventory disagree")
    return (
        input_files,
        _read_records(input_files["strict-results/validation.jsonl"]),
        _read_records(input_files["tolerance.jsonl"]),
        manifest,
        cases,
        measured["widths"],
    )


def _observed(image, exclusions, saturation):
    bad = ~np.isfinite(image) | (image >= saturation)
    for mask in exclusions.values():
        bad |= mask != 0
    return quality.measure(image, bad, gain=NOISE_GAIN)


def _reference(ids, widths, manifest, cases):
    """Choose the minimum measured HFR station within the observed prefix."""
    blocks = [ids[i : i + SIM.EXPOSURES] for i in range(0, len(ids), SIM.EXPOSURES)]
    if any(len(block) != SIM.EXPOSURES for block in blocks):
        raise ValueError("A strict prefix lacks a complete station")
    qualified = []
    for index, block in enumerate(blocks):
        series = [widths[ident] for ident in block]
        samples = [o["hfr"] for o in series if o["star_count"] > 0 and PROFILES.clean_hfr(o["hfr"])]
        if len(samples) >= 2:
            qualified.append((float(np.median(samples)), index))
    if not qualified:
        return {"station": None, "hfr": None, "frames": []}, ()
    value, index = min(qualified)
    repeats = []
    for ident in blocks[index]:
        case = cases[ident]
        image, bad = bridge.load_case(manifest, case)
        repeats.append(_observed(image, bad, case["saturation_adu"]))
    return {"station": index + 1, "hfr": value, "frames": blocks[index]}, quality.reference_tracks(repeats)


@lru_cache(maxsize=128)
def _confirmation(seed, field, arrival_ms, applied):
    # Scene identity and effective focus are renderer inputs. The decision
    # receives only the measured star catalog and the archived scan reference.
    scene = tolerance.scene_for(seed, field)
    midpoint = arrival_ms + SIM.Timing().exposure_ms // 2
    shot, _ = scene.render("arrival_confirmation", {"exposure_mid_ms": midpoint, "applied": applied})
    return _observed(shot.image, shot.masks, shot.metadata["saturation_adu"]), SIM.scenarios.sha256_array(
        shot.image
    )


def measure_rows(records, grades, manifest, cases, widths):
    for visit, row in records.items():
        seed, field, offset = visit
        by_prefix = {}
        for arm in ARMS:
            original = row[arm]
            grade = grades[visit]["arms"][arm]
            target, arrival = original["target"], original["elapsed_ms"]
            if (grade["target"], grade["arrival_ms"], grade["exposures"], grade["samples"]["0"]) != (
                target,
                arrival,
                original["exposures"],
                original["optical"],
            ):
                raise ValueError("Archived trajectory or zero-residual optical grade changed")
            metadata = {"seed": seed, "field": field, "offset": offset, "arm": arm, "baseline": original}
            if target is None:
                yield dict(metadata, observation=None, outcome="upstream_decline")
                continue
            prefix = original["exposures"]
            if prefix != original["station"] * SIM.EXPOSURES:
                raise ValueError("Reported prefix length does not match complete stations")
            if prefix not in by_prefix:
                ids = [validation.identify(seed, field, offset, i) for i in range(prefix)]
                by_prefix[prefix] = _reference(ids, widths, manifest, cases)
            reference, tracks = by_prefix[prefix]
            for residual in RESIDUALS:
                observed, image_digest = _confirmation(seed, field, arrival, target + residual)
                evidence = quality.compare(tracks, observed)
                independent = grade["samples"][tolerance.offset_key(residual)]
                if (
                    independent is not None
                    and independent["midpoint_ms"] != arrival + SIM.Timing().exposure_ms // 2
                ):
                    raise ValueError("Observed image and independent grade have different midpoints")
                yield dict(
                    metadata,
                    residual=residual,
                    observation=asdict(evidence),
                    outcome="confirmed_visit",
                    reference=reference,
                    final_sha256=image_digest,
                    independent=independent,
                    # A blank false landing would be unsafe even with no optical area grade.
                    independent_good=tolerance.passes(independent),
                    extra_exposures=1,
                    original_budget_allows_extra=prefix + 1 <= validation.progressive.FULL,
                )


def _calibrate(rows, metric):
    available = [row for row in rows if row["observation"]["reason"] == "measured"]
    good = [row["observation"][metric] for row in available if row["independent_good"]]
    misses = [row["observation"][metric] for row in available if not row["independent_good"]]
    # Fit only on other seeds, requiring at most 5% false flags among
    # supported good results. On ties retain the largest allowable cutoff.
    choices = [None, *quality.CUTOFFS[metric]]
    options = []
    for threshold in choices:
        if threshold is None:
            options.append((0, float("inf"), None))
            continue
        if good and sum(value > threshold for value in good) <= MAX_CALIBRATION_GOOD_FLAGS * len(good):
            options.append((sum(value > threshold for value in misses), threshold, threshold))
    return max(options)[2]


def _calibration(rows):
    primary = [
        row for row in rows if row["outcome"] == "confirmed_visit" and row["arm"] == validation.CANDIDATE
    ]
    return {
        seed: {
            metric: _calibrate([row for row in primary if row["seed"] != seed], metric)
            for metric in quality.CUTOFFS
        }
        for seed in validation.SEEDS
    }


def _score(rows, calibration, metric, cutoff, *, budget=False):
    counts = {
        "starts": len(rows),
        "upstream_declines": 0,
        "landed": 0,
        "original_good": 0,
        "original_misses": 0,
        "budget_unavailable": 0,
        "supported": 0,
        "good_flagged": 0,
        "misses_flagged": 0,
        "good_unsupported": 0,
        "misses_unsupported": 0,
        "delivered_good": 0,
        "unsafe_delivered": 0,
    }
    for row in rows:
        if row["outcome"] == "upstream_decline":
            counts["upstream_declines"] += 1
            continue
        counts["landed"] += 1
        good = row["independent_good"]
        counts["original_good" if good else "original_misses"] += 1
        if budget and not row["original_budget_allows_extra"]:
            counts["budget_unavailable"] += 1
            action = "unsupported"
        else:
            limit = calibration[row["seed"]][metric] if cutoff == "leave_one_seed_out" else cutoff
            action = quality.gate(quality.Comparison(**row["observation"]), metric, limit)
        counts["supported"] += action != "unsupported"
        counts[
            {
                ("flag", True): "good_flagged",
                ("flag", False): "misses_flagged",
                ("unsupported", True): "good_unsupported",
                ("unsupported", False): "misses_unsupported",
                ("keep", True): "delivered_good",
                ("keep", False): "unsafe_delivered",
            }[action, good]
        ] += 1
    return counts


def _aggregate(rows, calibration):
    groups = defaultdict(list)
    for row in rows:
        residuals = (row["residual"],) if row["outcome"] == "confirmed_visit" else RESIDUALS
        field = SIM.scenes.FAMILIES[row["field"]]
        for residual in residuals:
            categories = [
                (row["arm"], residual),
                (row["arm"], residual, row["field"]),
                (row["arm"], residual, "seed", row["seed"]),
            ]
            if field.offset is not None:
                categories.append((row["arm"], residual, "stellar"))
            if field.family == "pupil":
                categories.append((row["arm"], residual, "pupils"))
            for bucket in categories:
                groups["/".join(map(str, bucket))].append(row)
    result = {}
    for name, group in sorted(groups.items()):
        result[name] = {
            metric: {
                **{str(cutoff): _score(group, calibration, metric, cutoff) for cutoff in (None, *cutoffs)},
                "leave_one_seed_out": _score(group, calibration, metric, "leave_one_seed_out"),
                "leave_one_seed_out_with_existing_exposure_cap": _score(
                    group, calibration, metric, "leave_one_seed_out", budget=True
                ),
            }
            for metric, cutoffs in quality.CUTOFFS.items()
        }
    return result


def run(archive, signed, output):
    paths, records, grades, manifest, cases, widths = _inputs(archive, signed)
    rows = list(measure_rows(records, grades, manifest, cases, widths))
    calibration = _calibration(rows)
    summary = _aggregate(rows, calibration)
    output.mkdir()
    data = output / "observations.jsonl"
    with data.open("x") as stream:
        for row in rows:
            print(json.dumps(row, allow_nan=False, sort_keys=True, separators=(",", ":")), file=stream)
    clock = SIM.Timing()
    sources = (Path(__file__), Path(quality.__file__), Path(tolerance.__file__))
    PROFILES.dump(
        output / "protocol.json",
        {
            "dev_only": True,
            "runtime_eligible": False,
            "residuals": RESIDUALS,
            "seeds": validation.SEEDS,
            "arms": ARMS,
            "inputs": {str(path): ARCHIVE_DIGESTS[name] for name, path in paths.items()},
            "sources": {path.name: PROFILES.sha(path) for path in sources},
            "optical_area_limit_pct": 5,
            "extra_exposure_ms": clock.exposure_ms,
            "extra_readout_ms": clock.readout_ms,
            "extra_motion_commands": 0,
            "original_exposure_cap": validation.progressive.FULL,
            "frozen_cutoffs": quality.CUTOFFS,
            "calibrated_max_good_flag_fraction": MAX_CALIBRATION_GOOD_FLAGS,
            "calibrated_arm": validation.CANDIDATE,
            "reference_capture_count": SIM.EXPOSURES,
            "data_sha256": PROFILES.sha(data),
        },
    )
    PROFILES.dump(output / "summary.json", {"calibration": calibration, "comparisons": summary})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("signed", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
