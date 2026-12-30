"""Fixed-offset TREx station-night replication of the four-epoch diagnostic."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import date, timedelta
import json
from pathlib import Path

import numpy as np
import torch

from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval import coc_trex as trex, coc_trex_alignment as optical, coc_trex_alignment_pilot as pilot
from ml.eval import coc_trex_blockers as blockers, coc_trex_duplicates as native
from ml.eval import coc_trex_tracks as tracks, coc_trex_tracks_pilot as maps

PILOTS = {"atha_rgb-07": date(2024, 2, 8), "rabb_rgb-06": date(2024, 12, 9)}
OFFSETS = (-28, -14, 14, 28)
ROSTER = "39dc5832fe7e0aff1c4e9b67ccb27f5e88d8a6f3424fa1b9ec7d5117998a246b"


def schedule():
    return [(camera, start+timedelta(days=offset))
            for camera, start in PILOTS.items() for offset in OFFSETS]


def index(root):
    planned = trex.checked(root / "sources.txt", ROSTER).decode().splitlines()
    entries = json.loads((root / "downloads.json").read_bytes())
    if [r["path"] for r in entries] != planned or len(set(planned)) != len(planned):
        raise ValueError("Schedule or order changed")
    result = {}
    for record in entries:
        minute = trex.archive_minute(record["path"])
        if minute.start.hour != 6:
            raise ValueError("Wrong UTC hour")
        key = minute.camera, minute.start.date()
        result.setdefault(key, {})[minute.start.minute] = record
    if list(result) != schedule() or any(tuple(v) != maps.MINUTES for v in result.values()):
        raise ValueError("Incomplete fixed station roster")
    return result


def load_night(root, entries, identity):
    """Preserve native order and fail on unverified hardware, gaps or repeated pixels."""
    minutes, frames, pixels, hashes = {}, {}, {}, set()
    for minute, record in entries.items():
        info = trex.archive_minute(record["path"])
        path = root / "raw" / Path(record["path"]).name
        if path.stat().st_size != record["size"] or sha256_file(path) != record["sha256"]:
            raise ValueError("Received file changed")
        images, actual, times = trex.read_minute(path, info)
        if actual != identity or [slot for _, slot in times] != list(range(trex.SLOTS)):
            raise ValueError("Camera, optics, site or cadence differs from the frozen sample")
        minutes[minute] = {}
        for slot, (stamp, _) in enumerate(times):
            key = (minute, slot)
            minutes[minute][slot] = key
            raw = np.ascontiguousarray(images[..., slot])
            digest = trex.sha256(raw.tobytes()).digest()
            if digest in hashes:
                raise ValueError("Repeated full-resolution raster")
            hashes.add(digest)
            rgb = np.ascontiguousarray(raw[:, 36:516])
            pixels[key] = rgb
            frames[key] = (dict(utc=trex.iso(stamp)), native.luma(rgb))
    return minutes, frames, pixels


def anchors(slot):
    if type(slot) is not int or not 0 <= slot < trex.SLOTS:
        raise ValueError("Invalid target slot")
    return [(20, slot), divmod(20*trex.SLOTS+slot-112, trex.SLOTS), (0, slot), (3, slot)]


def templates(minutes, frames):
    return [maps.median_field([
        maps.structure(maps.median_field([
            frames[name][1] for slot, name in minutes[m].items() if parity is None or slot % 2 == parity
        ])) for m in maps.MINUTES
    ]) for parity in (0, 1, None)]


def support(columns, geometry, ages, shifted):
    stacks = tuple(zip(*columns, strict=True))
    tests = dict(sidereal=tracks.measure(geometry, *stacks, ages),
                 stationary=tracks.measure(geometry, *stacks, [0.]*4, stationary=True),
                 reversed=tracks.measure(geometry, *stacks, [-age for age in ages]),
                 swapped_times=tracks.measure(geometry, *stacks, [0., ages[2], ages[1], ages[3]]))
    for key, layer in (("shifted_interior", 1), ("shifted_full", 2)):
        control = columns.copy()
        control[layer] = shifted[layer]
        tests[key] = tracks.measure(geometry, *tuple(zip(*control, strict=True)), ages)
    return {k: v["exact"] for k, v in tests.items()}


def compare(current, previous, frames, pixels, geometry, age):
    a, b = pixels[current], pixels[previous]
    predicates = blockers.image_checks(native.model_grid(a), native.model_grid(b), np.array_equal(a, b))
    signals = optical.compare(*(optical.prepare(frames[k][1], geometry) for k in (current, previous)),
                              geometry, age)
    rim = signals["rim"]["shift_yx"]
    return dict(age_s=age, pairwise=signals["decision"], fixed_rim=bool(
                    rim is not None and np.linalg.norm(rim) <= optical.MAX_ZERO_SHIFT),
                other=pilot.available(predicates["predicates"]),
                vetoes=[k for k, v in predicates["predicates"].items() if v])


def one_night(camera, day, entries, identity, root, calibration):
    result = dict(camera=camera, date=day.isoformat(), attempted=trex.SLOTS)
    unavailable = sum("unavailable" in v for v in entries.values())
    if unavailable:
        return dict(result, unavailable=unavailable, evaluated=0, supported=0)
    try:
        minutes, frames, pixels = load_night(root, entries, identity)
        geometry, _ = pilot.load_geometry(calibration, camera, [v[0] for v in frames.values()], identity)
    except (ValueError, OSError, KeyError) as exc:
        return dict(result, invalid=str(exc), evaluated=0, supported=0)
    template = templates(minutes, frames)
    rows = []
    for slot in range(trex.SLOTS):
        keys = anchors(slot)
        times = [trex.utc(frames[k][0]["utc"]) for k in keys]
        ages = [(times[0]-t).total_seconds() for t in times]
        if any(abs(a-b) > 2*trex.MAX_SLOT_JITTER_SECONDS
               for a, b in zip(ages, (0, 336, 1200, 1020), strict=True)):
            raise ValueError("Changed slot or lag")
        columns = [maps.catalogs(k, minutes, frames, template, geometry) for k in keys]
        shifted = {i: maps.catalogs(keys[i], minutes, frames, template, geometry, attack=i == 1) for i in (1, 2)}
        evidence = support(columns, geometry, ages, shifted)
        pairs = [compare(keys[0], keys[j], frames, pixels, geometry, ages[j]) for j in (1, 2)]
        rows.append(dict(slot=slot, checks=evidence, pairs=pairs))
    return dict(result, evaluated=len(rows), rows=rows, **summarize(rows))


def summarize(rows):
    controls = {k: sum(r["checks"][k]["supported"] for r in rows) for k in maps.CONTROL_NAMES}
    failed = any(count for k, count in controls.items() if k != "stationary")
    candidates = [r for r in rows if r["checks"]["sidereal"]["supported"]
                  and all(p["fixed_rim"] and p["other"] for p in r["pairs"])]
    return dict(
        controls=controls, failed_controls=failed,
        tracks=sum(r["checks"]["sidereal"]["supported"] for r in rows),
        rim_both=sum(all(p["fixed_rim"] for p in r["pairs"]) for r in rows),
        other_both=sum(all(p["other"] for p in r["pairs"]) for r in rows),
        pairwise_both=sum(all(p["pairwise"] == "aligned" and p["other"] for p in r["pairs"]) for r in rows),
        original_clear_both=sum(all(not p["vetoes"] for p in r["pairs"]) for r in rows),
        vetoes=dict(Counter(k for r in rows for p in r["pairs"] for k in p["vetoes"])),
        supported=0 if failed else len(candidates))


@torch.inference_mode()
def run(root, pilot_root, study, camera, out):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    if any(sha256_file(m.__file__) != digest for m, digest in blockers.FROZEN_SOURCES.items()):
        raise ValueError("Frozen image check code changed")
    _, _, provenance, _ = pilot.rows_for_run(pilot_root, study)
    nights = []
    for (station, day), entries in index(root).items():
        if camera != station:
            continue
        item = one_night(camera, day, entries, provenance["stations"][camera], root,
                         pilot_root / "trex/calibration")
        print(camera, day, item["evaluated"], item["supported"], item.get("invalid"), flush=True)
        nights.append(item)
    write_json(out, dict(nights=nights, schedule=ROSTER, source=sha256_file(__file__),
                         inputs=sha256_file(root / "downloads.json"),
                         runtime_eligible=False, final_test_used=False, labels_used=False,
                         limits="Overlapping targets, noncausal minute stacks, exploratory station samples only."))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "pilot_root", "study", "out"):
        cli.add_argument("--"+key.replace("_", "-"), type=Path, required=True)
    cli.add_argument("--camera", choices=PILOTS, required=True)
    run(**vars(cli.parse_args()))
