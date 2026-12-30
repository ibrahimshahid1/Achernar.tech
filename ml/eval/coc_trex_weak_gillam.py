"""Cross-check Gillam's absolute skymap against independent optical tracks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval import coc_trex as trex
from ml.eval import coc_trex_alignment_pilot as alignment, coc_trex_tracks as tracks
from ml.eval import coc_trex_tracks_pilot as frozen, coc_trex_weak_sky as weak


SPOT_SLOT = 10
NEAR_LAG = 336
FAR_LAG = 1200
CROSSCHECK_MAX_PX = 1.5


def track_points(minutes, frames, geom, baseline):
    """Reconstruct the accepted exact target track centers with the frozen rules."""
    target = minutes[20][SPOT_SLOT]
    matches = [{r["id"]: r for r in baseline["rows"][str(lag)]} for lag in (NEAR_LAG, FAR_LAG)]
    ids = [target, matches[0][target]["previous_id"], matches[1][target]["previous_id"], minutes[3][SPOT_SLOT]]
    origin_time = trex.utc(frames[target][0]["utc"])
    ages = [(origin_time - trex.utc(frames[name][0]["utc"])).total_seconds() for name in ids]
    template = []
    for parity in (0, 1, None):
        plates = [frozen.structure(frozen.median_field(
            [frames[name][1] for slot, name in minutes[minute].items() if parity is None or slot % 2 == parity]))
            for minute in frozen.MINUTES]
        template.append(frozen.median_field(plates))
    columns = [frozen.catalogs(name, minutes, frames, template, geom) for name in ids]
    even, odd, exact = tuple(zip(*columns, strict=True))
    anchor = even[0]
    expected = [geom.project(anchor.yx, -age) if age else anchor.yx for age in ages]
    keep = ~tracks.stationary_aliases(anchor, odd)
    for layer in (1, 2):
        keep &= np.linalg.norm(expected[layer] - anchor.yx, axis=1) >= tracks.MIN_SPAN
    for layer, projected in enumerate(expected):
        for catalogs in (even, odd, exact):
            keep &= tracks.correspond(anchor, catalogs[layer], projected) >= 0
    check = tracks.measure(geom, even, odd, exact, ages)["exact"]
    if check["tracks"] != int(keep.sum()) or not check["supported"]:
        raise ValueError("Cannot reproduce positive frozen exact Gillam support")
    association = tracks.correspond(anchor, exact[0], expected[0])
    return exact[0].yx[association[keep]], origin_time.timestamp()


def near_catalog(points, predicted, offset):
    """Unique nearest bright-star matches and residual distribution across tracks."""
    distance, index = cKDTree(predicted + offset).query(points)
    keep = distance <= CROSSCHECK_MAX_PX
    return dict(
        tracks=len(points), unique_catalog_matches=int(len(np.unique(index[keep]))),
        median_nearest_catalog_px=float(np.median(distance)),
        nearest_quartiles_px=np.quantile(distance, [.25, .75]).tolist(),
    )


def run(prior, study, catalog, reference, out):
    if out.exists():
        raise FileExistsError(out)
    archived = json.loads(trex.checked(reference, frozen.ALIGNMENT_SHA))
    if not archived["research_only"] or archived["runtime_eligible"] or archived["final_test_used"]:
        raise ValueError("Expected calibration-only archive")
    camera = frozen.CAMERA
    bright = weak.load_catalog(catalog)
    minutes, frames, station = frozen.native_roster(prior, study, camera=camera)
    geometry, info = alignment.load_geometry(prior / "trex/calibration", camera,
                                             [r for r, _ in frames.values()], station)
    plates, times, _ = weak.stack_minutes(minutes, frames)
    catalog_positions = np.stack([weak.catalog_yx(bright, geometry, info["skymap_lat_lon"], seconds) for seconds in times])
    use = weak.common_probes(catalog_positions, geometry)
    train = use & (bright[:, 0] % 2 == 0)
    holdout = use & ~train
    inward = ndimage.distance_transform_edt(geometry.core)
    for epoch in catalog_positions[1, list(weak.LATE)]:
        indices = np.flatnonzero(holdout)
        distances = ndimage.map_coordinates(inward, epoch[indices].T, order=1, prefilter=False)
        holdout[indices] &= distances >= max(weak.CONTROL_RADII) + np.sqrt(2) * weak.LOCAL_RADIUS + 4
    fields = np.stack([weak.point_response(fold) for fold in plates])
    train_values = weak.photometry(fields[0, list(weak.EARLY)], catalog_positions[0, list(weak.EARLY)][:, train],
                                   weak.SHIFT_GRID)
    fitted = weak.SHIFT_GRID[np.average(train_values, axis=-1, weights=weak.trim_weights(bright[train, 1]))
                             .mean(axis=0).argmax()]
    held_fields = fields[1, list(weak.LATE)]
    held_points = catalog_positions[1, list(weak.LATE)][:, holdout]
    no_shift = weak.photometry(held_fields, held_points, weak.OFFSET)
    corrected = weak.photometry(held_fields, held_points + fitted, weak.OFFSET)
    weights = weak.trim_weights(bright[holdout, 1])
    track_yx, exact_utc = track_points(minutes, frames, geometry, archived)
    target_catalog = weak.catalog_yx(bright[bright[:, 0] % 2 != 0], geometry, info["skymap_lat_lon"], [exact_utc])[0]
    target_catalog = target_catalog[np.isfinite(target_catalog).all(axis=-1)]
    write_json(out, dict(
        research_only=True, runtime_eligible=False, final_test_used=False, camera=camera,
        source=dict(code=sha256_file(__file__), photometry_code=sha256_file(weak.__file__),
                    frozen_alignment=frozen.ALIGNMENT_SHA, catalog=weak.CATALOG_SHA),
        fitted_yx=fitted.tolist(), fit_stars=int(train.sum()), held_out_stars=int(holdout.sum()),
        held_out_plates=dict(nominal=weak.summarize_sample(no_shift, weights),
                             corrected=weak.summarize_sample(corrected, weights)),
        exact_frozen_track_match=dict(nominal=near_catalog(track_yx, target_catalog, 0),
                                      corrected=near_catalog(track_yx, target_catalog, fitted)),
        support_only="Gillam-specific translation fit on 06:00/01/03 even exposures and even Hipparcos IDs, "
                     "evaluated on 06:14/15/20 odd exposures and odd IDs and by frozen independent exact tracks. "
                     "Exploratory after observing the first control miss. No camera-independent correction inferred.",
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "study", "catalog", "reference", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
