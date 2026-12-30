"""Catalog-free compact sky correlation with paired detector differencing."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy import ndimage

from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval import coc_trex as trex, coc_trex_alignment as alignment
from ml.eval import coc_trex_alignment_pilot as pilot, coc_trex_tracks_pilot as tracks
from ml.eval import coc_trex_weak_sky as weak


PAIRS = ((0, 3), (1, 4), (2, 5))
MODE_SPEEDS = {"sidereal": 1., "stationary": 0., "reversed": -1., "slow": .5, "fast": 1.5}
SIDE_OFFSETS = dict(zip([f"off_sidereal_{k}" for k in range(8)],
                        [(0, 6), (4, 4), (6, 0), (4, -4), (0, -6), (-4, -4), (-6, 0), (-4, 4)],
                        strict=True))
CLIP_QUANTILE = .995
SEED = 127
INJECT_LEVELS = (.5, 1., 2., 4.)


def difference(near, distant):
    """A compact point-scale band in which temporally fixed pixels cancel."""
    residual = near - distant
    return (ndimage.gaussian_filter(residual, weak.FILTER[0])
            - ndimage.gaussian_filter(residual, weak.FILTER[1]))


def correlation(x, y):
    x = x - x.mean(axis=-1, keepdims=True)
    y = y - y.mean(axis=-1, keepdims=True)
    numerator = np.sum(x * y, axis=-1)
    denominator = np.sqrt(np.sum(x * x, axis=-1) * np.sum(y * y, axis=-1))
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)


def support(geometry, age):
    points = np.column_stack((geometry.rows[::4], geometry.columns[::4]))
    directions = {name: geometry.project(points, speed * age) if speed else points
                  for name, speed in MODE_SPEEDS.items()}
    directions.update({name: directions["sidereal"] + offset for name, offset in SIDE_OFFSETS.items()})
    directions["shift_control"] = directions["sidereal"] - weak.ARTIFICIAL_SHIFT
    distances = ndimage.distance_transform_edt(geometry.core)
    usable = np.isfinite(np.stack(list(directions.values()))).all(axis=(0, 2))
    for pose in directions.values():
        inward = ndimage.map_coordinates(distances, pose[usable].T, order=1, prefilter=False)
        usable[np.flatnonzero(usable)] &= inward >= 4
    return points[usable], {key: value[usable] for key, value in directions.items()}


def appearance(plate, points, poses):
    early = plate[0][tuple(points.T)]
    late = np.stack([ndimage.map_coordinates(plate[1], geometry.T, order=1, prefilter=False)
                     for geometry in poses.values()])
    early_limit = np.quantile(np.abs(early), CLIP_QUANTILE)
    late_limit = np.quantile(np.abs(late), CLIP_QUANTILE, axis=-1)[:, None]
    early = np.clip(early, -early_limit, early_limit)
    late = np.clip(late, -late_limit, late_limit)
    scores = correlation(early, late)
    quadrant = (points[:, 0] > alignment.CENTER) * 2 + (points[:, 1] > alignment.CENTER)
    quad = [float(correlation(early[quadrant == k], late[0][quadrant == k])) for k in range(4)]
    numbers = dict(zip(poses, scores.tolist(), strict=True))
    return dict(sidereal_by_quadrant=quad, correlations=numbers,
                sidereal_beats_all_comparators=bool(scores[0] > scores[1:].max() and sum(r > 0 for r in quad) >= 3))


def render_sources(geometry, midpoint, times):
    """Inject a catalog-free PSF constellation at physical projected positions."""
    options = np.column_stack((geometry.rows, geometry.columns))
    sample = np.random.default_rng(SEED).choice(options, size=512, replace=False, axis=0)
    footprints = np.stack([geometry.project(sample, seconds - midpoint) for seconds in times.ravel()])
    core_margin = ndimage.distance_transform_edt(geometry.core)
    good = np.isfinite(footprints).all(axis=(0, 2))
    for footprint in footprints:
        inward = ndimage.map_coordinates(core_margin, footprint[good].T, order=1, prefilter=False)
        good[np.flatnonzero(good)] &= inward >= 6
    candidates = footprints[:, good]
    keep = []
    for idx, point in enumerate(candidates[0]):
        if not keep or np.min(np.linalg.norm(candidates[0][keep] - point, axis=1)) >= 10:
            keep.append(idx)
        if len(keep) >= 64:
            break
    shapes = np.stack([weak.gaussians(geometry.core.shape, candidates[look, keep]) for look in range(len(footprints))])
    return shapes.reshape((*times.shape, *geometry.core.shape)), len(keep)


def study_camera(geometry, plates, times):
    injections, count = render_sources(geometry, float(times.mean()), times)
    results = []
    for fold in (0, 1):
        for index, (early, late) in enumerate(PAIRS):
            alternate_early, alternate_late = PAIRS[(index + 1) % len(PAIRS)]
            age = float(times[1 - fold, late] - times[fold, early])
            points, poses = support(geometry, age)
            raster = np.stack((
                difference(plates[fold, early], plates[fold, alternate_late]),
                difference(plates[1 - fold, late], plates[1 - fold, alternate_early]),
            ))
            unit = np.stack((
                difference(injections[fold, early], injections[fold, alternate_late]),
                difference(injections[1 - fold, late], injections[1 - fold, alternate_early]),
            ))
            nominal = appearance(raster, points, poses)
            shift_pose = dict(poses)
            # Apply a +4,-3 translation to the later differential field by
            # sampling the unchanged field at the inverse translation.
            shift_pose["sidereal"] = poses["shift_control"]
            shift_result = appearance(raster, points, shift_pose)["correlations"]["sidereal"]
            positive = {str(level): appearance(raster + level * unit, points, poses)
                        for level in INJECT_LEVELS}
            results.append(dict(parity=fold, early_minute=tracks.MINUTES[early], late_minute=tracks.MINUTES[late],
                                age_s=age, pixels=len(points), observed=nominal, shifted_late_sidereal_r=shift_result,
                                injected=positive))
    return dict(injected_sources=count, tests=results,
                observed_preference_count=sum(r["observed"]["sidereal_beats_all_comparators"] for r in results),
                injected_preference_counts={
                     str(level): sum(r["injected"][str(level)]["sidereal_beats_all_comparators"] for r in results)
                     for level in INJECT_LEVELS
                })


def run(prior, study, out):
    if out.exists():
        raise FileExistsError(out)
    results = {}
    for camera in sorted(pilot.MAPS):
        minutes, frames, identity = tracks.native_roster(prior, study, camera=camera)
        geometry, _ = pilot.load_geometry(
            prior / "trex/calibration", camera, [row for row, _ in frames.values()], identity,
        )
        plates, times, _ = weak.stack_minutes(minutes, frames)
        results[camera] = study_camera(geometry, plates, times)
    write_json(out, dict(
        research_only=True, runtime_eligible=False, final_test_used=False, stations=results,
        source=dict(code=sha256_file(__file__), photometry_code=sha256_file(weak.__file__),
                    signed_pilot=trex.PILOT, signed_matched=pilot.MATCHED_MANIFEST),
        limitations="Station-night diagnostics only. Tests share exposures and real sky conditions. "
                    "Compact pattern covariance provides supporting motion evidence without identifying stars. "
                    "Spatial samples and nearby motion placebos are correlated. Equal-peak plate injections "
                    "verify sensitivity to this compact synthetic field and do not model sensor response.",
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "study", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
