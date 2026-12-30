"""Run the frozen native alignment probe privately on the pinned TREx pilot."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.io import readsav
import torch

from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval import coc_trex as trex, coc_trex_alignment as alignment, coc_trex_blockers as blockers
from ml.eval import coc_trex_duplicates as native, coc_trex_timing as timing

BASELINE_SHA = "2212af251eeda148acccf712dd3738f9da072ff675b702d81ff8cf835afb643c"
MATCHED_MANIFEST = "b75131bcfddd6c603a92c4a2277edba37d318342259bd70082438d891793ec89"
MAPS = {
    "atha_rgb-07": ("atha_20231003_v01.sav", "20240901",
                    "25603596e9fdfd48efa99bfdb394f9c08e9057a775de34384130da91eec9164b"),
    "gill_rgb-04": ("gill_20230923_v01.sav", "20240716",
                    "90a6e50a779100c3a0fb2f6cb6cc93833c1019c351d08e8e5c780d77fdbf26ee"),
    "rabb_rgb-06": ("rabb_20240827_v01.sav", "20250919",
                    "b9164c50a996654f4a0701caa24034cb94d37419cf1887868f9b5334fcf77fbf"),
}
SPACINGS = (3, 336, 1200)
CONTROL_SLOTS = (0, 5, 10, 15)


def load_geometry(directory, camera, records, identity):
    name, next_date, expected = MAPS[camera]
    path = directory / name
    if sha256_file(path) != expected:
        raise ValueError("Unexpected official skymap")
    mapping = readsav(path, python_dict=True)["skymap"][0]
    setup = mapping["GENERATION_INFO"][0]
    start = datetime.strptime(setup["VALID_INTERVAL_START"].decode(), "%Y%m%d%H").replace(tzinfo=timezone.utc)
    stop = datetime.strptime(next_date, "%Y%m%d").replace(tzinfo=timezone.utc)
    columns, rows = np.meshgrid(np.arange(553), np.arange(480))
    latitude = float(mapping["SITE_MAP_LATITUDE"])
    longitude = float((mapping["SITE_MAP_LONGITUDE"] + 180) % 360 - 180)
    stations = (mapping["SITE_UID"].decode() + "_" + mapping["IMAGER_UID"].decode(),
                mapping["PROJECT_UID"].decode())
    if (stations != (camera, "rgb") or setup["IMG_FLIP"].tolist() != [0, 0]
            or not np.array_equal(rows, mapping["FULL_ROW"])
            or not np.array_equal(columns, mapping["FULL_COLUMN"])
            or not records or any(not start <= trex.utc(r["utc"]) < stop for r in records)):
        raise ValueError("Skymap validity, measured station or raster disagrees with pilot")
    geometry = alignment.Geometry(*(mapping[k][:, 36:516] for k in (
        "FULL_ELEVATION", "FULL_AZIMUTH", "FULL_IGNORE")), latitude)
    # Matched camera and lens custody come from the pinned pilot manifests.
    # Athabasca's stream0 header and optical skymap carry different locations.
    return geometry, dict(skymap_lat_lon=[latitude, longitude],
                          stream0_lat_lon=[identity["latitude"], identity["longitude"]],
                          projected_latitude_deg=latitude, rim_sectors=len(geometry.rim))


def available(predicates):
    if set(predicates) != set(blockers.CHECKS):
        raise ValueError("Unexpected frozen image predicates")
    return all(not predicates[key] for key in blockers.CHECKS if key != "core_alignment")


def summarize(rows):
    return dict(
        pairs=len(rows), decisions=dict(Counter(r["decision"] for r in rows)),
        star_reasons=dict(Counter(r["stars"]["reason"] for r in rows)),
        rim_supported=sum(r["rim"]["shift_yx"] is not None for r in rows),
        core_supported=sum(r["stars"]["shift_yx"] is not None for r in rows),
        other_image_checks_clear=sum(available(r["frozen"]) for r in rows),
        frozen_image_checks_clear=sum(not any(r["frozen"].values()) for r in rows),
        aligned_other_image_checks_clear=sum(r["decision"] == "aligned" and available(r["frozen"]) for r in rows),
        aligned_with_other_vetoes=dict(Counter(
            key for r in rows if r["decision"] == "aligned"
            for key, reason in r["frozen"].items() if key != "core_alignment" and reason)),
    )


def grouped(rows):
    return dict(all=summarize(rows), cameras={camera: summarize([r for r in rows if r["camera"] == camera])
                                            for camera in sorted({r["camera"] for r in rows})})


def controls(source, other, rng):
    def move(y, x):
        return ndimage.shift(source, (y, x, 0), order=1, mode="nearest", prefilter=False)

    shifted = move(4, -3)
    center = alignment.R <= alignment.RADIUS + 1
    yield "exact", source
    yield "jpeg55", native.encode(source, "JPEG", quality=55)
    yield "gain_offset", native.quantize(source * 1.12 + 5)
    yield "noise3", native.quantize(source + rng.normal(0, 3, size=source.shape))
    veil = 10 * np.exp(-((alignment.Y - 275)**2 + (alignment.X - 251)**2) / (2 * 65**2))
    yield "diffuse_veil", native.quantize(source + veil[..., None])
    yield "global_4_-3", shifted
    yield "global_subpixel", move(-1.5, 2.25)
    yield "interior_4_-3", np.where(center[..., None], shifted, source)
    yield "swapped_interior", np.where(center[..., None], other, source)
    yield "rim_4_-3", np.where(center[..., None], source, shifted)
    yield "bezel_only", np.where(center[..., None], 20, source)
    yield "flat", np.full_like(source, 20)


def rows_for_run(prior, study):
    pilot, matched = prior / "verified/pilot", study / "matched/verified/pilot"
    records = blockers.read_receipt(pilot / "manifest.json", trex.PILOT)
    more = blockers.read_receipt(matched / "manifest.json", MATCHED_MANIFEST)
    provenance = blockers.read_receipt(matched / "provenance.json", blockers.MATCHED_PROVENANCE)
    receipt = blockers.read_receipt(study / "blockers/result.json", BASELINE_SHA)
    frozen = blockers.read_receipt(prior / "verified/trex-metrics.json", timing.TREX_REFERENCE)
    timed = blockers.read_receipt(study / "timing/verified-timing.json", blockers.TIMING_RECEIPT)
    extended = blockers.read_receipt(study / "matched/verified/matched.json", blockers.MATCHED_RECEIPT)
    expected = blockers.source_rows(timed, extended, frozen, records, more)
    if (receipt["runtime_eligible"] or receipt["final_test_used"] or receipt["code"] != sha256_file(blockers.__file__)
            or extended["sources"]["matched_manifest"] != MATCHED_MANIFEST
            or provenance["manifest_sha256"] != MATCHED_MANIFEST):
        raise ValueError("Inconsistent private experiment receipts")
    for spacing in SPACINGS:
        for row, reference in zip(receipt["rows"][str(spacing)], expected[spacing], strict=True):
            if (any(row[k] != reference[k] for k in ("id", "previous_id", "camera"))
                    or row["age_s"] != reference["age"] or row["first_decision"] != reference["content"]):
                raise ValueError("Pair roster or frozen content decision differs from signed inputs")
    return (pilot, {r["id"]: r for r in records}), (matched, {r["id"]: r for r in more}), provenance, receipt


@torch.inference_mode()
def run(prior, study, out):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    (pilot, base), (matched, more), provenance, reference = rows_for_run(prior, study)
    geometry, calibration = {}, {}
    for camera, identity in provenance["stations"].items():
        geometry[camera], calibration[camera] = load_geometry(
            prior / "trex/calibration", camera, [r for r in more.values() if r["camera"] == camera], identity)

    @lru_cache(maxsize=48)
    def frame(spacing, name):
        root, lookup = (pilot, base) if spacing == 3 else (matched, more)
        row = lookup[name]
        rgb = native.native_frame(root, row)
        return rgb, alignment.prepare(native.luma(rgb), geometry[row["camera"]])

    results = {}
    for spacing in SPACINGS:
        items = []
        for row in reference["rows"][str(spacing)]:
            now, old, camera, age = (row[k] for k in ("id", "previous_id", "camera", "age_s"))
            _, current = frame(spacing, now)
            _, previous = frame(spacing, old)
            match = alignment.compare(current, previous, geometry[camera], age)
            items.append(dict(id=now, previous_id=old, camera=camera, age_s=age, frozen=row["predicates"], **match))
        results[spacing] = items
    common = [{r["id"]: r for r in results[lag]} for lag in SPACINGS[1:]]
    if common[0].keys() != common[1].keys() or len(common[0]) != 60:
        raise ValueError("Retrospective target identity changed")

    synthetic = {}
    rng = np.random.default_rng(126)
    for first, second in zip(results[336], results[336][20:] + results[336][:20], strict=True):
        name, camera = first["id"], first["camera"]
        if trex.nominal_slot(trex.utc(more[name]["utc"])) not in CONTROL_SLOTS:
            continue
        if camera == second["camera"]:
            raise ValueError("Swap control requires an independent station")
        source, previous = frame(336, name)
        other, _ = frame(336, second["id"])
        grid = native.model_grid(source)
        for control, rgb in controls(source, other, rng):
            evidence = alignment.prepare(native.luma(rgb), geometry[camera])
            comparison = alignment.compare(evidence, previous, geometry[camera], age=0)
            frozen = blockers.image_checks(native.model_grid(rgb), grid, np.array_equal(rgb, source))["predicates"]
            synthetic.setdefault(control, []).append(dict(id=name, camera=camera, frozen=frozen, **comparison))
    if any(len(rows) != 12 for rows in synthetic.values()):
        raise ValueError("Incomplete intervention source sample")

    def aligned_targets(rows, other_checks=False):
        return {row["id"] for row in rows if row["decision"] == "aligned"
                and (not other_checks or available(row["frozen"]))}

    write_json(out, dict(
        research_only=True, runtime_eligible=False, final_test_used=False,
        source=dict(candidate=sha256_file(alignment.__file__), runner=sha256_file(__file__),
                    frozen_baseline=BASELINE_SHA, prior=trex.PILOT, matched=MATCHED_MANIFEST,
                    skymaps={k: v[2] for k, v in MAPS.items()}),
        limitations="Registration evidence only. Adjacent sidereal rotation is too small to independently "
                    "exclude every sensor-fixed artifact. Rim signals cannot verify the interior. Controls "
                    "reuse three station-nights and age zero for unchanged source captures. No cloud truth "
                    "or operational pairing is inferred. Availability summaries preserve every other frozen veto.",
        parameters=dict(max_shift_native_px=alignment.MAX_SHIFT, control_slots=CONTROL_SLOTS, seed=126),
        calibration=calibration,
        pilot_summary={lag: grouped(rows) for lag, rows in results.items()},
        matched_target_summary=dict(
            targets=len(common[0]), aligned_at_both=len(aligned_targets(results[336]) & aligned_targets(results[1200])),
            aligned_other_checks_clear_at_both=len(aligned_targets(results[336], True)
                                                   & aligned_targets(results[1200], True))),
        control_summary={kind: grouped(rows) for kind, rows in synthetic.items()},
        rows=results, controls=synthetic,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "study", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
