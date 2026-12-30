"""Replay the frozen peripheral alignment diagnostic on the fixed extra nights."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scipy import ndimage

from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval import coc_trex as trex
from ml.eval import coc_trex_alignment_pilot as pilot
from ml.eval import coc_trex_offset_nights as offsets
from ml.eval import coc_trex_rim as rim
from ml.eval import coc_trex_rim_pilot as frozen

NIGHT_RECEIPTS = {
    "atha_rgb-07": "f1ec81695f96b185160dcf72aa313f2bbf7bfa07c1758ffb8f5dd898495f0d95",
    "rabb_rgb-06": "e274f0688e9b70c097097598b02668a3ed70b291fdb921fca11eaa0160a1441b",
}
OFFSET_SOURCE = "56e53b92319ea997e86e9f5e880772d0496ffb74e5f7095563bd91ac74e8f6fa"
DOWNLOADS = "e785788f1f21ffd739e41e884a246cafb6843b889ffaf572f22f762763da4a60"
ESTIMATOR = "f5f32e78a2dfb4f075ea440f83a8baedbad7437fd9ac5960ba77fefae8946ed5"
PILOT = "9b7076ad98678235af6f913a28276f85244c087756d48ba9a9e5ab15a974b65f"
LAGS = (336, 1200)


def night_controls(minutes, frames, peer_sources, regions, enrolled, same_minute):
    controls = {}
    for slot in pilot.CONTROL_SLOTS:
        source = frames[minutes[20][slot]][1]
        for kind, now, old, expected in frozen.intervention_images(
                source, peer_sources[slot], frozen.READOUT_SEED + slot):
            result = rim.compare(rim.prepare(now), rim.prepare(old), regions, enrolled)
            controls.setdefault(kind, []).append(dict(slot=slot, expected_morphology=expected,
                                                      expected_candidate=expected, measurement=result))
        shifted = ndimage.shift(source, (4., -3.), order=1, mode="nearest", prefilter=False)
        result = rim.compare(rim.prepare(shifted), rim.prepare(source), regions, same_minute)
        controls.setdefault("single_minute_calibration", []).append(
            dict(slot=slot, expected_morphology=(4., -3.), expected_candidate=None, measurement=result))
    return controls


def one_night(camera, day, frames, minutes, calibration, identity, archived, peer_sources):
    geometry, _ = pilot.load_geometry(calibration, camera, [r for r, _ in frames.values()], identity)
    regions = rim.sectors(geometry)
    plates, short = frozen.prepare_plates(minutes, frames)
    enrolled, same_minute = rim.enroll(regions, plates), rim.enroll(regions, short)
    rows = {lag: [] for lag in LAGS}
    prepared = {}
    archive_rows = archived["rows"]
    if [r["slot"] for r in archive_rows] != list(range(trex.SLOTS)):
        raise ValueError("Archived offset target slots changed")
    calibration_keys = {key for minute in frozen.CALIBRATION_MINUTES for key in minutes[minute].values()}
    for slot, archived_row in enumerate(archive_rows):
        target, near, far, _ = offsets.anchors(slot)
        for lag, key, baseline in zip(LAGS, (near, far), archived_row["pairs"], strict=True):
            stamp, old = (trex.utc(frames[k][0]["utc"]) for k in (target, key))
            age = (stamp - old).total_seconds()
            if {target, key} & calibration_keys:
                raise ValueError("Offset evaluation overlaps calibration frames")
            if (target != minutes[20][slot] or age != baseline["age_s"]
                    or abs(age - lag) > 2 * trex.MAX_SLOT_JITTER_SECONDS):
                raise ValueError("Unexpected pair slot or measured age")
            for k in (target, key):
                if k not in prepared:
                    prepared[k] = rim.prepare(frames[k][1])
            result = rim.compare(prepared[target], prepared[key], regions, enrolled)
            rows[lag].append(dict(id=target, previous_id=key, measurement=result, age_s=age,
                                  old_rim_supported=baseline["fixed_rim"],
                                  all_other_image_checks_clear=baseline["other"]))
    controls = night_controls(minutes, frames, peer_sources, regions, enrolled, same_minute)
    checks = {kind: frozen.control_summary(values) for kind, values in controls.items()}
    real = {lag: frozen.real_summary(values) for lag, values in rows.items()}
    for result in real.values():
        result["original_rim_near_zero"] = result.pop("old_rim_supported")
    summary = dict(
        camera=camera, date=day.isoformat(), status="evaluated", evaluated=trex.SLOTS,
        light_response_sectors=len(enrolled), calibrated_sectors=len(regions),
        within_minute_control_sectors=len(same_minute), real=real, matched=frozen.matched_summary(rows),
        original_rim_both=archived["rim_both"], other_checks_clear_both=archived["other_both"],
        original_stellar_tracks=archived["tracks"], original_track_control_failure=archived["failed_controls"],
        illumination_qualifiers={i: a.stats for i, a in enrolled.items()}, controls=checks,
        failed_negative_controls=[kind for kind, values in checks.items() if values["candidate"]["false_support"]],
    )
    return summary, dict(rows=rows, controls=controls)


def read_evidence(root):
    schedule = {}
    for camera, digest in NIGHT_RECEIPTS.items():
        receipt = json.loads(trex.checked(root / "evidence" / f"{camera}.json", digest))
        if (receipt["source"] != OFFSET_SOURCE or receipt["inputs"] != DOWNLOADS
                or receipt["schedule"] != offsets.ROSTER
                or any(receipt[k] for k in ("runtime_eligible", "final_test_used", "labels_used"))):
            raise ValueError("Offset night receipt sources changed")
        schedule.update({(camera, r["date"]): r for r in receipt["nights"] if r["camera"] == camera})
    return schedule


def run(root, prior, study, out):
    summary_out = out.with_name(out.stem + "-summary.json")
    if out.exists() or summary_out.exists():
        raise FileExistsError("Offset result already exists")
    modules = {offsets: OFFSET_SOURCE, rim: ESTIMATOR, frozen: PILOT}
    if any(sha256_file(module.__file__) != digest for module, digest in modules.items()):
        raise ValueError("Expected the frozen peripheral and offset methods")
    trex.checked(root / "downloads.json", DOWNLOADS)
    _, _, provenance, _ = pilot.rows_for_run(prior, study)
    identity = provenance["stations"]
    scheduled = offsets.index(root)
    evidence = read_evidence(root)
    if set(evidence) != {(camera, day.isoformat()) for camera, day in scheduled}:
        raise ValueError("Offset date and camera roster changed")
    fixed_peers, peer_dates = {}, {}
    for (camera, day), entries in scheduled.items():
        if camera in fixed_peers or any("unavailable" in r for r in entries.values()):
            continue
        minutes, frames, _ = offsets.load_night(root, entries, identity[camera])
        fixed_peers[camera] = {slot: frames[minutes[20][slot]][1] for slot in pilot.CONTROL_SLOTS}
        peer_dates[camera] = day.isoformat()

    summaries, details = [], []
    for (camera, day), entries in scheduled.items():
        baseline = evidence[camera, day.isoformat()]
        unavailable = sum("unavailable" in r for r in entries.values())
        if unavailable:
            if baseline["unavailable"] != unavailable or baseline["evaluated"]:
                raise ValueError("Offset availability differs from frozen evidence")
            summaries.append(dict(camera=camera, date=day.isoformat(), status="unavailable",
                                  unavailable_minutes=unavailable, evaluated=0))
            continue
        peer = next(k for k in fixed_peers if k != camera)
        minutes, frames, _ = offsets.load_night(root, entries, identity[camera])
        summary, detail = one_night(camera, day, frames, minutes, prior / "trex/calibration",
                                    identity[camera], baseline, fixed_peers[peer])
        summaries.append(summary)
        details.append(dict(camera=camera, date=day.isoformat(), **detail))
        print(camera, day, summary["evaluated"], summary["light_response_sectors"], flush=True)
    report = dict(
        research_only=True, runtime_eligible=False, final_test_used=False, calibration_extension=True,
        nights=summaries, cross_camera_control_sources=peer_dates,
        sources=dict(runner=sha256_file(__file__), offset_source=OFFSET_SOURCE, downloads=DOWNLOADS,
                     roster=offsets.ROSTER, frozen_estimator=ESTIMATOR, frozen_pilot=PILOT,
                     original_offset_receipts=NIGHT_RECEIPTS),
        limitations="The historical dates are fixed offsets from the two original pilot nights. "
                    "This is a frozen-method research replication over overlapping within-night pairs. "
                    "Peripheral estimates cannot establish star alignment, timing, or eligibility.",
    )
    write_json(out, dict(report, details=details))
    write_json(summary_out, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "study", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
