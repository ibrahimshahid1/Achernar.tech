"""Challenge TREx single-exposure coherence under different detector references."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval import coc_trex as trex
from ml.eval import coc_trex_alignment_pilot as pilot
from ml.eval import coc_trex_depth as depth
from ml.eval import coc_trex_offset_nights as offsets
from ml.eval import coc_trex_tracks_pilot as tracks
from ml.eval import coc_trex_weak_differential as differential


NIGHTS = (
    ("gill_rgb-04", "2024-01-01", "pilot"),
    ("atha_rgb-07", "2024-03-07", "offset"),
    ("rabb_rgb-06", "2025-01-06", "offset"),
    ("rabb_rgb-06", "2024-12-09", "pilot"),
)
METHODS = ("ten_frame_reference", "one_frame_reference", "spatial_band", "spatial_whitened")
SCENARIOS = ("nominal", "copied_early_pixels", "late_timestamp_plus_360s")
WRONG_AGE_S = 360
RMS_SIGMA_PX = 8.
RMS_FLOOR_QUANTILE = .2


def spatial_whiten(band, core):
    """Normalize the compact band with a local detector-space RMS."""
    scale = np.sqrt(ndimage.gaussian_filter(np.square(band), RMS_SIGMA_PX))
    floor = max(float(np.quantile(scale[core], RMS_FLOOR_QUANTILE)), np.finfo(scale.dtype).eps)
    return band / np.maximum(scale, floor)


def make_fields(image, single_reference, stack_reference, core):
    # Promote before subtraction, including between native integer rasters.
    image = np.asarray(image, dtype=np.float64)
    band = differential.difference(image, 0)
    return {
        "ten_frame_reference": differential.difference(image, stack_reference),
        "one_frame_reference": differential.difference(image, single_reference),
        "spatial_band": band,
        "spatial_whitened": spatial_whiten(band, core),
    }


def score(first, second, pose):
    measure = differential.appearance((first, second), *pose)
    scores = measure["correlations"]
    strongest = max((name for name in scores if name != "sidereal"), key=scores.__getitem__)
    return dict(strongest_control=strongest, margin_r=scores["sidereal"] - scores[strongest], **measure)


def measure_night(geometry, minutes, frames):
    folds = [depth.fold_minutes(minutes, frames, fold) for fold in (0, 1)]
    references = [[images.mean(axis=0, dtype=np.float64) for images in stack] for stack, _ in folds]
    trials = []
    for fold, (early_images, early_stamps) in enumerate(folds):
        other = 1 - fold
        late_images, late_stamps = folds[other]
        for pair, (early, late) in enumerate(differential.PAIRS):
            alternate_early, alternate_late = differential.PAIRS[(pair + 1) % len(differential.PAIRS)]
            for index in range(trex.SLOTS // 2):
                age = float(late_stamps[late][index] - early_stamps[early][index])
                correct_pose = differential.support(geometry, age)
                incorrect_pose = differential.support(geometry, age + WRONG_AGE_S)
                early_raster = early_images[early][index]
                early_fields = make_fields(early_raster, early_images[alternate_late][index],
                                           references[fold][alternate_late], geometry.core)
                late_fields = make_fields(late_images[late][index], late_images[alternate_early][index],
                                          references[other][alternate_early], geometry.core)
                duplicate_fields = make_fields(early_raster, late_images[alternate_early][index],
                                               references[other][alternate_early], geometry.core)
                measurements = {
                    method: {
                        "nominal": score(early_fields[method], late_fields[method], correct_pose),
                        "copied_early_pixels": score(early_fields[method], duplicate_fields[method], correct_pose),
                        "late_timestamp_plus_360s": score(early_fields[method], late_fields[method], incorrect_pose),
                    }
                    for method in METHODS
                }
                trials.append(dict(
                    early_parity=fold, early_minute=tracks.MINUTES[early], late_minute=tracks.MINUTES[late],
                    age_s=age, group=index, measurements=measurements,
                    nominal_support=len(correct_pose[0]), wrong_time_support=len(incorrect_pose[0]),
                ))
    return trials


def summarize(trials):
    output = []
    for method in METHODS:
        for scenario in SCENARIOS:
            rows = [trial["measurements"][method][scenario] for trial in trials]
            margins = [row["margin_r"] for row in rows]
            output.append(dict(
                method=method, scenario=scenario, trials=len(rows),
                preferred=sum(row["sidereal_beats_all_comparators"] for row in rows),
                median_sidereal_r=float(np.median([row["correlations"]["sidereal"] for row in rows])),
                median_stationary_r=float(np.median([row["correlations"]["stationary"] for row in rows])),
                median_margin_r=float(np.median(margins)),
                margin_q1_r=float(np.quantile(margins, .25)),
                margin_q3_r=float(np.quantile(margins, .75)),
            ))
    return output


def verify_baseline(trials, prior_trials):
    exact = [trial for trial in prior_trials if trial["exposures_per_endpoint"] == 1]
    identifiers = ("early_parity", "early_minute", "late_minute", "age_s", "group")
    for trial, expected in zip(trials, exact, strict=True):
        baseline = trial["measurements"]["ten_frame_reference"]["nominal"]
        if (any(trial[k] != expected[k] for k in identifiers)
                or trial["nominal_support"] != expected["sampled_pixels"]
                or baseline["sidereal_beats_all_comparators"] != expected["sidereal_beats_all_comparators"]
                or any(not np.isclose(score, expected["correlations"][control], atol=1e-12, rtol=0)
                       for control, score in baseline["correlations"].items())):
            raise ValueError("Original single-exposure correlation did not reproduce")


def run(prior, study, windows, depth_result, out):
    out.mkdir(mode=0o700)
    _, _, provenance, _ = pilot.rows_for_run(prior, study)
    calibration = prior / "trex/calibration"
    roster = {(camera, day.isoformat()): entries for (camera, day), entries in offsets.index(windows).items()}
    frozen = json.loads(depth_result.read_bytes())
    if not frozen["research_only"] or frozen["runtime_eligible"] or frozen["final_test_used"]:
        raise ValueError("Expected research-only endpoint-depth receipt")
    baselines = {(row["camera"], row["date"]): row["trials"]
                 for row in frozen["nights"] if row["status"] == "evaluated"}
    nights = []
    for camera, day, source in NIGHTS:
        if source == "pilot":
            minutes, frames, station = tracks.native_roster(prior, study, camera=camera)
        else:
            station = provenance["stations"][camera]
            minutes, frames, pixels = offsets.load_night(windows, roster[(camera, day)], station)
            del pixels
        if {trex.utc(row["utc"]).date().isoformat() for row, _ in frames.values()} != {day}:
            raise ValueError("Archive UTC date changed")
        geometry, _ = pilot.load_geometry(calibration, camera, [row for row, _ in frames.values()], station)
        trials = measure_night(geometry, minutes, frames)
        verify_baseline(trials, baselines[(camera, day)])
        summary = summarize(trials)
        nights.append(dict(camera=camera, date=day, source=source, trials=trials, summary=summary))
        print(camera, day, [(row["method"], row["scenario"], row["preferred"]) for row in summary], flush=True)

    write_json(out / "reference.json", dict(
        research_only=True, runtime_eligible=False, final_test_used=False,
        nights=nights, baseline_reproduced=sum(len(night["trials"]) for night in nights),
        methods=dict(one_frame_reference="Same parity and relative slot in the frozen alternate minute",
                     ten_frame_reference="All ten frames of the same parity in the frozen alternate minute",
                     spatial_band="Compact detector-space band without temporal subtraction",
                     spatial_whitened="Compact band with no temporal subtraction, divided by local RMS"),
        sources=dict(code=sha256_file(__file__), frozen_depth_result=sha256_file(depth_result),
                     motion_code=sha256_file(differential.__file__), signed_pilot=trex.PILOT,
                     signed_matched=pilot.MATCHED_MANIFEST, signed_offset_roster=offsets.ROSTER),
        limitations="Four deliberately selected station-nights. The exact detector copy preserves the later "
                    "timestamp and its original reference assignment. The +360 s timestamp uses a separate "
                    "common aperture under its own wrong-time and offset controls. All comparisons share "
                    "sky conditions. Local filtering does not establish absolute astrometry or runtime safety.",
    ))
    fields = ["camera", "date", "source", *nights[0]["summary"][0].keys()]
    with (out / "reference.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for night in nights:
            meta = {key: night[key] for key in ("camera", "date", "source")}
            writer.writerows(meta | row for row in night["summary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "study", "windows", "depth-result", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
