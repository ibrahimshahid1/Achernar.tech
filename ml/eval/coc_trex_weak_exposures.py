"""Probe exact IBR-126 TREx pairs with catalog-centered aperture photometry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval import coc_trex as trex, coc_trex_alignment as alignment
from ml.eval import coc_trex_alignment_pilot as pilot, coc_trex_tracks_pilot as tracks
from ml.eval import coc_trex_weak_sky as weak


LAGS = (336, 1200)
CONTROLS = ("catalog", "swapped_times", "reversed_motion", "target_interior_shifted")


def probe(image, points, weights):
    response = weak.photometry([image], [points], weak.OFFSET)
    summary = weak.summarize_sample(response, weights)
    return summary["matched_dn"], summary["exceeds_all_local_placebos"]


def pair_preferred(images, points, expected, weights):
    """Both endpoints must beat their local controls and the other timestamp."""
    correct = [probe(image, coords, weights) for image, coords in zip(images, expected, strict=True)]
    wrong = [probe(image, coords, weights)[0] for image, coords in zip(images, points, strict=True)]
    return [bool(wins and signal > score_wrong) for (signal, wins), score_wrong in zip(correct, wrong, strict=True)]


def exact_response(image, template):
    residual = image - template
    return ndimage.gaussian_filter(residual, weak.FILTER[0]) - ndimage.gaussian_filter(residual, weak.FILTER[1])


def run(prior, study, catalog, reference, out):
    if out.exists():
        raise FileExistsError(out)
    archived = json.loads(trex.checked(reference, tracks.ALIGNMENT_SHA))
    if not archived["research_only"] or archived["runtime_eligible"] or archived["final_test_used"]:
        raise ValueError("Expected calibration-only archive")
    bright = weak.load_catalog(catalog)
    outputs = {}
    for camera in sorted(pilot.MAPS):
        minutes, frames, identity = tracks.native_roster(prior, study, camera=camera)
        row_by_lag = {lag: {row["id"]: row for row in archived["rows"][str(lag)] if row["camera"] == camera}
                      for lag in LAGS}
        targets = set(row_by_lag[LAGS[0]])
        if len(targets) != trex.SLOTS or targets != set(row_by_lag[LAGS[1]]) or targets != set(minutes[20].values()):
            raise ValueError("Pair cohort differs from the frozen reference")
        geom, info = pilot.load_geometry(prior / "trex/calibration", camera,
                                         [r for r, _ in frames.values()], identity)
        plates, times, _ = weak.stack_minutes(minutes, frames)
        select = weak.common_probes(np.stack([
            weak.catalog_yx(bright, geom, info["skymap_lat_lon"], stamps) for stamps in times
        ]), geom)
        chosen = sorted(targets | {row["previous_id"] for rows in row_by_lag.values() for row in rows.values()})
        if not select.any():
            raise ValueError("No common catalog support for this camera")
        dates = {name: trex.utc(frames[name][0]["utc"]) for name in chosen}
        utc = np.asarray([dates[name].timestamp() for name in chosen])
        projected = weak.catalog_yx(bright[select], geom, info["skymap_lat_lon"], utc)
        pose = dict(zip(chosen, projected, strict=True))

        templates = plates.mean(axis=1)
        exact = {}
        tampered = {}
        for name in chosen:
            _, image = frames[name]
            opposite = 1 - trex.nominal_slot(dates[name]) % 2
            exact[name] = exact_response(image, templates[opposite])
            if name in targets:
                shifted = ndimage.shift(image, weak.ARTIFICIAL_SHIFT, order=1, prefilter=False, mode="nearest")
                altered = np.where(alignment.R <= alignment.RADIUS + 1, shifted, image)
                tampered[name] = exact_response(altered, templates[opposite])

        outputs[camera] = dict(stars=int(select.sum()), targets=len(targets), lags={})
        distance = ndimage.distance_transform_edt(geom.core)
        both_lags = {control: set(targets) for control in CONTROLS}
        for lag, rows in row_by_lag.items():
            statistics = {control: dict(current_preferred=0, previous_preferred=0, paired_preferred=0)
                          for control in CONTROLS}
            passed = {control: set() for control in CONTROLS}
            for name, row in rows.items():
                previous = row["previous_id"]
                age = (dates[name] - dates[previous]).total_seconds()
                if age != row["age_s"]:
                    raise ValueError("Exact exposure age changed")
                current_yx, previous_yx = pose[name], pose[previous]
                backwards_current = geom.project(previous_yx, -age)
                backwards_previous = geom.project(current_yx, age)
                probes = (current_yx, previous_yx, backwards_current, backwards_previous)
                finite = np.isfinite(probes).all(axis=(0, 2))
                for coordinates in probes:
                    inward = ndimage.map_coordinates(distance, coordinates[finite].T, order=1, prefilter=False)
                    finite[np.flatnonzero(finite)] &= inward >= max(weak.CONTROL_RADII) + 3
                if not finite.any():
                    raise ValueError("No common paired probe support")
                current_yx, previous_yx, backwards_current, backwards_previous = [p[finite] for p in probes]
                weights = weak.trim_weights(bright[select, 1][finite])
                images = (exact[name], exact[previous])
                straight = (current_yx, previous_yx)
                swapped = (previous_yx, current_yx)
                reversed_motion = (backwards_current, backwards_previous)
                tests = {
                    "catalog": pair_preferred(images, swapped, straight, weights),
                    "swapped_times": pair_preferred(images, straight, swapped, weights),
                    "reversed_motion": pair_preferred(images, straight, reversed_motion, weights),
                    "target_interior_shifted": pair_preferred((tampered[name], exact[previous]), swapped, straight, weights),
                }
                for control, (current, old) in tests.items():
                    item = statistics[control]
                    item["current_preferred"] += current
                    item["previous_preferred"] += old
                    item["paired_preferred"] += current and old
                    if current and old:
                        passed[control].add(name)
            for control, kept in passed.items():
                both_lags[control] &= kept
            outputs[camera]["lags"][lag] = statistics
        outputs[camera]["paired_preferred_both_lags"] = {key: len(names) for key, names in both_lags.items()}

    write_json(out, dict(
        research_only=True, runtime_eligible=False, final_test_used=False, stations=outputs,
        source=dict(code=sha256_file(__file__), photometry_code=sha256_file(weak.__file__), catalog=weak.CATALOG_SHA,
                    alignment_receipt=tracks.ALIGNMENT_SHA, signed_pilot=trex.PILOT,
                    signed_matched=pilot.MATCHED_MANIFEST),
        criterion="Both exact endpoints beat all 36 local off-trail placebo scores and the wrong-time position.",
        limits="One station-night per camera, exact exposures share sky and detector conditions and some are reused "
               "across tests. The fixed detector template uses only opposite-parity exposures. "
               "Placebo ranks do not estimate false-positive rates or provide operational eligibility.",
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "study", "catalog", "reference", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
