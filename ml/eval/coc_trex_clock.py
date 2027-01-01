"""Compare candidate TREx lags on one shared detector aperture per exposure pair."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import ndimage

from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval import coc_trex as trex
from ml.eval import coc_trex_alignment_pilot as pilot
from ml.eval import coc_trex_depth as depth
from ml.eval import coc_trex_offset_nights as offsets
from ml.eval import coc_trex_reference as reference
from ml.eval import coc_trex_tracks_pilot as tracks
from ml.eval import coc_trex_weak_differential as differential
from ml.eval import coc_trex_weak_sky as weak


OFFSETS_S = (-360, -180, -60, 0, 60, 180, 360)
DECLARATIONS = {"original": 0, "late_timestamp_plus_360s": 360}
TIE_ATOL = 1e-12


def candidates(declared_age):
    return [declared_age + offset for offset in OFFSETS_S if declared_age + offset > 0]


def shared_aperture(geometry, lags):
    points = np.column_stack((geometry.rows[::4], geometry.columns[::4]))
    projected = {key: geometry.project(points, key) for key in lags}
    shifted = {key: pose - weak.ARTIFICIAL_SHIFT for key, pose in projected.items()}
    inward = ndimage.distance_transform_edt(geometry.core)
    usable = np.isfinite(np.stack([*projected.values(), *shifted.values()])).all(axis=(0, 2))
    for pose in (points, *projected.values(), *shifted.values()):
        selected = np.flatnonzero(usable)
        margins = ndimage.map_coordinates(inward, pose[selected].T, order=1, prefilter=False)
        usable[selected] &= margins >= 4
    if not np.any(usable):
        raise ValueError("Candidate lag grids share no calibrated pixels")
    return points[usable], {key: value[usable] for key, value in projected.items()}, {
        key: value[usable] for key, value in shifted.items()
    }


def compare_lags(first, second, points, projected, shifted):
    leading = first[tuple(points.T)]
    poses = (points, *projected.values(), *shifted.values())
    trailing = np.stack([ndimage.map_coordinates(second, pos.T, order=1, prefilter=False) for pos in poses])
    a_limit = np.quantile(np.abs(leading), differential.CLIP_QUANTILE)
    b_limit = np.quantile(np.abs(trailing), differential.CLIP_QUANTILE, axis=-1)[:, None]
    results = differential.correlation(np.clip(leading, -a_limit, a_limit), np.clip(trailing, -b_limit, b_limit))
    count = len(projected)
    return float(results[0]), dict(zip(projected, results[1:count + 1].tolist(), strict=True)), dict(
        zip(shifted, results[count + 1:].tolist(), strict=True)
    )


def rank_lags(grid, scores, shifted, stationary):
    if not grid:
        return dict(winner_s=None, tie_count=0, margin_runner_up_r=None, margin_control_r=None)
    best = max(scores[age] for age in grid)
    tied = [age for age in grid if np.isclose(scores[age], best, rtol=0, atol=TIE_ATOL)]
    if len(tied) != 1:
        return dict(winner_s=None, tie_count=len(tied), margin_runner_up_r=0., margin_control_r=None)
    winner = tied[0]
    others = [scores[age] for age in grid if age != winner]
    return dict(winner_s=winner, tie_count=1,
                margin_runner_up_r=best - max(others) if others else None,
                margin_control_r=best - max(stationary, shifted[winner]))


def measure_night(geometry, minutes, frames):
    folds = [depth.fold_minutes(minutes, frames, fold) for fold in (0, 1)]
    refs = [[images.mean(axis=0, dtype=np.float64) for images in stack] for stack, _ in folds]
    trials = []
    for fold, (early_images, early_stamps) in enumerate(folds):
        other = 1 - fold
        late_images, late_stamps = folds[other]
        for pair, (early, late) in enumerate(differential.PAIRS):
            alternate_early, alternate_late = differential.PAIRS[(pair + 1) % len(differential.PAIRS)]
            for index in range(trex.SLOTS // 2):
                age = float(late_stamps[late][index] - early_stamps[early][index])
                ages = {name: age + offset for name, offset in DECLARATIONS.items()}
                grids = {name: candidates(declared) for name, declared in ages.items()}
                lags = sorted(set().union(*grids.values()))
                points, projected, shifted = shared_aperture(geometry, lags)
                early_raster = early_images[early][index]
                first = differential.difference(early_raster.astype(float), refs[fold][alternate_late])
                real = differential.difference(late_images[late][index].astype(float), refs[other][alternate_early])
                copy = differential.difference(early_raster.astype(float), refs[other][alternate_early])
                scenarios = []
                for evidence, raster in (("original_pixels", real), ("copied_early_pixels", copy)):
                    stationary, scores, controls = compare_lags(first, raster, points, projected, shifted)
                    for name, grid in grids.items():
                        scenarios.append(dict(
                            pixels=evidence, clock=name, declared_age_s=ages[name], excluded=len(OFFSETS_S) - len(grid),
                            stationary_r=stationary, candidates=[
                                dict(age_s=lag, correlation=scores[lag], shifted_r=controls[lag]) for lag in grid
                            ],
                            **rank_lags(grid, scores, controls, stationary),
                        ))
                trials.append(dict(early_parity=fold, early_minute=tracks.MINUTES[early],
                                   late_minute=tracks.MINUTES[late], slot_group=index,
                                   actual_age_s=age, sampled_pixels=len(points), scenarios=scenarios))
    return trials


def summarize(trials):
    output = []
    for pixels in ("original_pixels", "copied_early_pixels"):
        for clock in DECLARATIONS:
            rows = [(trial["actual_age_s"], scenario) for trial in trials for scenario in trial["scenarios"]
                    if scenario["pixels"] == pixels and scenario["clock"] == clock]
            resolved = [(age, scenario) for age, scenario in rows if scenario["winner_s"] is not None]
            controlled = [(age, scenario) for age, scenario in resolved if scenario["margin_control_r"] > TIE_ATOL]
            errors = [abs(age - scenario["winner_s"]) for age, scenario in resolved]
            output.append(dict(
                pixels=pixels, clock=clock, trials=len(rows),
                ties=sum(scenario["tie_count"] > 1 for _, scenario in rows),
                empty=sum(scenario["tie_count"] == 0 for _, scenario in rows),
                nonpositive_candidates_excluded=sum(scenario["excluded"] for _, scenario in rows),
                actual_lag_wins=sum(abs(age - scenario["winner_s"]) <= TIE_ATOL for age, scenario in resolved),
                declared_lag_wins=sum(abs(scenario["declared_age_s"] - scenario["winner_s"]) <= TIE_ATOL
                                      for _, scenario in resolved),
                any_lag_beats_controls=len(controlled),
                actual_lag_wins_and_beats_controls=sum(abs(age - scenario["winner_s"]) <= TIE_ATOL
                                                       for age, scenario in controlled),
                declared_lag_wins_and_beats_controls=sum(
                    abs(scenario["declared_age_s"] - scenario["winner_s"]) <= TIE_ATOL for _, scenario in controlled
                ),
                median_absolute_lag_error_s=float(np.median(errors)) if errors else None,
            ))
    return output


def run(prior, study, windows, out):
    out.mkdir(mode=0o700)
    _, _, provenance, _ = pilot.rows_for_run(prior, study)
    roster = {(camera, day.isoformat()): entries for (camera, day), entries in offsets.index(windows).items()}
    nights = []
    for camera, day, source in reference.NIGHTS:
        if source == "pilot":
            minutes, frames, station = tracks.native_roster(prior, study, camera=camera)
        else:
            station = provenance["stations"][camera]
            minutes, frames, pixels = offsets.load_night(windows, roster[(camera, day)], station)
            del pixels
        if {trex.utc(row["utc"]).date().isoformat() for row, _ in frames.values()} != {day}:
            raise ValueError("Archive UTC date changed")
        geometry, _ = pilot.load_geometry(prior / "trex/calibration", camera, [row for row, _ in frames.values()], station)
        trials = measure_night(geometry, minutes, frames)
        summary = summarize(trials)
        nights.append(dict(camera=camera, date=day, source=source, trials=trials, summary=summary))
        print(camera, day, [(row["pixels"], row["clock"], row["actual_lag_wins"],
                             row["declared_lag_wins"], row["any_lag_beats_controls"]) for row in summary], flush=True)

    write_json(out / "clock.json", dict(
        research_only=True, runtime_eligible=False, final_test_used=False, offsets_s=OFFSETS_S,
        declared_age_errors_s=DECLARATIONS, tie_atol=TIE_ATOL, nights=nights,
        sources=dict(code=sha256_file(__file__), reference_roster_code=sha256_file(reference.__file__),
                     depth_code=sha256_file(depth.__file__), motion_code=sha256_file(differential.__file__),
                     signed_pilot=trex.PILOT, signed_matched=pilot.MATCHED_MANIFEST, signed_offset_roster=offsets.ROSTER),
        limitations="Four selected nights and a metadata-seeded discrete search. Ranking uses only tested "
                    "correlations. A unique winner that beats stationarity and its shifted comparator is a "
                    "diagnostic only. Both metadata scenarios and the exact pixel copy use identical common "
                    "support and the same ten-exposure detector references. Age assessment uses archive headers.",
    ))
    fields = ["camera", "date", "source", *nights[0]["summary"][0].keys()]
    with (out / "clock.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for night in nights:
            meta = {key: night[key] for key in ("camera", "date", "source")}
            writer.writerows(meta | row for row in night["summary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "study", "windows", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
