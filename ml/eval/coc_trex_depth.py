"""Measure how compact TREx motion evidence changes with exposure count."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval import coc_trex as trex
from ml.eval import coc_trex_alignment_pilot as pilot
from ml.eval import coc_trex_offset_nights as offsets
from ml.eval import coc_trex_tracks_pilot as tracks
from ml.eval import coc_trex_weak_differential as differential


DEPTHS = (1, 2, 5, 10)


def exposure_groups(size, depth):
    """Partition chronological frames while spreading each stack across the minute."""
    if size % depth:
        raise ValueError("Exposure depth must divide the number of frames in the fold")
    return np.arange(size).reshape(depth, size // depth).T


def fold_minutes(minutes, frames, fold):
    epoch_images = []
    epoch_times = []
    for minute in tracks.MINUTES:
        keys = [key for slot, key in sorted(minutes[minute].items()) if slot % 2 == fold]
        if len(keys) != trex.SLOTS // 2:
            raise ValueError("Incomplete parity fold")
        rows, images = zip(*(frames[key] for key in keys), strict=True)
        epoch_images.append(np.asarray(images))
        epoch_times.append(np.array([trex.utc(row["utc"]).timestamp() for row in rows]))
    return epoch_images, epoch_times


def study_night(geometry, minutes, frames):
    folds = [fold_minutes(minutes, frames, fold) for fold in (0, 1)]
    references = [[images.mean(axis=0, dtype=np.float64) for images in stack] for stack, _ in folds]
    trials = []
    for fold, (early_images, early_stamps) in enumerate(folds):
        other = 1 - fold
        late_images, late_stamps = folds[other]
        for pair, (early, late) in enumerate(differential.PAIRS):
            alternate_early, alternate_late = differential.PAIRS[(pair + 1) % len(differential.PAIRS)]
            for depth in DEPTHS:
                groups = exposure_groups(trex.SLOTS // 2, depth)
                for index, group in enumerate(groups):
                    early_at = early_stamps[early][group].mean()
                    late_at = late_stamps[late][group].mean()
                    age = float(late_at - early_at)
                    points, poses = differential.support(geometry, age)
                    first = differential.difference(early_images[early][group].mean(axis=0, dtype=np.float64),
                                                    references[fold][alternate_late])
                    second = differential.difference(late_images[late][group].mean(axis=0, dtype=np.float64),
                                                     references[other][alternate_early])
                    result = differential.appearance((first, second), points, poses)
                    scores = result["correlations"]
                    strongest = max((name for name in scores if name != "sidereal"), key=scores.__getitem__)
                    trials.append(dict(
                        early_parity=fold, early_minute=tracks.MINUTES[early], late_minute=tracks.MINUTES[late],
                        age_s=age, exposures_per_endpoint=depth, group=index,
                        early_span_s=float(np.ptp(early_stamps[early][group])),
                        late_span_s=float(np.ptp(late_stamps[late][group])),
                        sampled_pixels=len(points), strongest_control=strongest,
                        margin_r=scores["sidereal"] - scores[strongest], **result,
                    ))
    return trials


def summarize(trials):
    results = []
    for depth in DEPTHS:
        rows = [trial for trial in trials if trial["exposures_per_endpoint"] == depth]
        margins = [row["margin_r"] for row in rows]
        results.append(dict(
            exposures_per_endpoint=depth, trials=len(rows),
            preferred=sum(row["sidereal_beats_all_comparators"] for row in rows),
            median_sidereal_r=float(np.median([row["correlations"]["sidereal"] for row in rows])),
            median_stationary_r=float(np.median([row["correlations"]["stationary"] for row in rows])),
            median_translated_r=float(np.median([row["correlations"]["shift_control"] for row in rows])),
            median_best_control_r=float(np.median([row["correlations"][row["strongest_control"]] for row in rows])),
            median_margin_r=float(np.median(margins)),
            margin_q1_r=float(np.quantile(margins, .25)),
            margin_q3_r=float(np.quantile(margins, .75)),
        ))
    return results


def run(prior, study, windows, out):
    out.mkdir(mode=0o700)
    _, _, provenance, _ = pilot.rows_for_run(prior, study)
    calibration = prior / "trex/calibration"
    nights = []

    def evaluate(camera, day, source, minutes, frames, station):
        geometry, _ = pilot.load_geometry(calibration, camera, [row for row, _ in frames.values()], station)
        trials = study_night(geometry, minutes, frames)
        summary = summarize(trials)
        nights.append(dict(camera=camera, date=day, source=source, status="evaluated", trials=trials, summary=summary))
        print(camera, day, [(item["preferred"], item["trials"]) for item in summary], flush=True)

    for camera in sorted(pilot.MAPS):
        minutes, frames, station = tracks.native_roster(prior, study, camera=camera)
        day = trex.utc(next(iter(frames.values()))[0]["utc"]).date().isoformat()
        evaluate(camera, day, "pilot", minutes, frames, station)

    for (camera, day), entries in offsets.index(windows).items():
        unavailable = sum("unavailable" in entry for entry in entries.values())
        if unavailable:
            nights.append(dict(camera=camera, date=day.isoformat(), source="offset", status="unavailable",
                               missing_minutes=unavailable))
            continue
        station = provenance["stations"][camera]
        minutes, frames, pixels = offsets.load_night(windows, entries, station)
        del pixels
        evaluate(camera, day.isoformat(), "offset", minutes, frames, station)

    write_json(out / "depth.json", dict(
        research_only=True, runtime_eligible=False, final_test_used=False,
        nights=nights, sources=dict(code=sha256_file(__file__), algorithm=sha256_file(differential.__file__),
                                   signed_pilot=trex.PILOT, signed_matched=pilot.MATCHED_MANIFEST,
                                   signed_offset_roster=offsets.ROSTER, offset_receipts=sha256_file(windows / "downloads.json")),
        limitations="Exact means one exposure at each scored endpoint. Every depth uses separate ten-exposure "
                    "detector references from other epochs in the matching parity. Stacks are averaged in native "
                    "pixels and projected at their mean actual UTCs. Groups, depths and paired parities share sky "
                    "conditions and reference frames; counts and interquartile ranges are descriptive. Relative "
                    "compact coherence does not identify catalog stars or qualify a runtime pair.",
    ))
    fields = ["camera", "date", "source", "status", "missing_minutes", *nights[0]["summary"][0].keys()]
    with (out / "depth.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for night in nights:
            meta = {field: night[field] for field in fields if field in night and field != "trials"}
            for row in night.get("summary", [{}]):
                writer.writerow(meta | row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "study", "windows", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
