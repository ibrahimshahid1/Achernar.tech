"""Apply the frozen peripheral probe to the three authenticated TREx pilot nights."""
from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval import coc_trex as trex
from ml.eval import coc_trex_alignment as native
from ml.eval import coc_trex_alignment_pilot as pilot
from ml.eval import coc_trex_duplicates as frame_io
from ml.eval import coc_trex_rim as rim
from ml.eval import coc_trex_tracks_pilot as tracks

CALIBRATION_MINUTES = (1, 3)
READOUT_SEED = 127
CONTROL_TOLERANCE = 1.25


def prepare_plates(minutes, frames):
    def plate(minute, slots):
        return rim.prepare(tracks.median_field([frames[minutes[minute][slot]][1] for slot in slots]))

    groups = [[plate(minute, range(parity, trex.SLOTS, 2)) for minute in CALIBRATION_MINUTES]
              for parity in (0, 1)]
    # Clock downgrade: split one capture minute into four disjoint groups.
    # These groups cannot establish calibration persistence between epochs.
    same_minute = [[plate(CALIBRATION_MINUTES[0], range(start, trex.SLOTS, 4))
                    for start in (parity, parity + 2)] for parity in (0, 1)]
    return groups, same_minute


def intervention_images(source, other, seed):
    """Apply known spatial changes independently of the enrolled camera pattern."""
    shifted = ndimage.shift(source, (4., -3.), order=1, mode="nearest", prefilter=False)
    core = native.R <= native.RADIUS + 1
    rng = np.random.default_rng(seed)
    readout = ndimage.gaussian_filter(rng.standard_normal(source.shape), 2.)
    readout = 1.5 * readout / np.std(readout) + 1.5 * np.sin(native.Y * .31)
    hot = rng.random(source.shape) < .003
    readout[hot] += 40.

    def pixelize(image):
        return np.clip(np.rint(image), 0, 255).astype(np.float32)

    yield "identity", source, source, (0., 0.)
    yield "gain_offset", pixelize(1.12 * source + 5.), source, (0., 0.)
    yield "global_4_-3", shifted, source, (4., -3.)
    yield "global_subpixel", ndimage.shift(source, (-1.5, 2.25), order=1, mode="nearest",
                                          prefilter=False), source, (-1.5, 2.25)
    yield "shifted_behind_readout", pixelize(shifted + readout), pixelize(source + readout), (4., -3.)
    yield "rim_4_-3", np.where(core, source, shifted), source, (4., -3.)
    yield "interior_swap", np.where(core, other, source), source, (0., 0.)
    yield "cross_camera", other, source, None
    yield "rotated_periphery", source[::-1, ::-1], source, None
    fixed = pixelize(20. + readout)
    yield "readout_only", pixelize(fixed * 1.12 + 5.), fixed, None
    yield "flat", np.full_like(source, 20.), source, None
    yield "clipped", np.full_like(source, 255.), source, None


def real_summary(rows):
    cases = [row["measurement"] for row in rows]
    shifts = [case["candidate_shift_yx"] for case in cases]
    supported = [bool(np.linalg.norm(shift) <= native.MAX_ZERO_SHIFT) if shift is not None else False
                 for shift in shifts]
    return dict(
        pairs=len(rows),
        old_rim_supported=sum(row["old_rim_supported"] for row in rows),
        morphology_supported=sum(n["morphology_shift_yx"] is not None for n in cases),
        candidate_supported=sum(s is not None for s in shifts),
        candidate_near_zero=sum(supported),
        candidate_near_zero_and_all_other_image_checks_clear=sum(
            flag and row["all_other_image_checks_clear"] for flag, row in zip(supported, rows, strict=True)),
        all_other_image_checks_clear=sum(row["all_other_image_checks_clear"] for row in rows),
        reasons=dict(Counter(n["reason"] for n in cases)),
    )


def control_summary(rows):
    def counts(field, expected_key):
        shifts = [r["measurement"][field] for r in rows]
        return dict(
            estimated=sum(s is not None for s in shifts),
            accurate=sum(s is not None and row[expected_key] is not None
                         and bool(np.linalg.norm(np.subtract(s, row[expected_key])) <= CONTROL_TOLERANCE)
                         for row, s in zip(rows, shifts, strict=True)),
            false_support=sum(s is not None and row[expected_key] is None
                              for row, s in zip(rows, shifts, strict=True)),
        )
    return dict(cases=len(rows), morphology=counts("morphology_shift_yx", "expected_morphology"),
                candidate=counts("candidate_shift_yx", "expected_candidate"))


def matched_summary(rows):
    by_lag = [{r["id"]: r for r in rows[lag]} for lag in (336, 1200)]
    if by_lag[0].keys() != by_lag[1].keys() or len(by_lag[0]) != trex.SLOTS:
        raise ValueError("Changed common two-lag target population")
    pairs = list(zip(by_lag[0].values(), [by_lag[1][key] for key in by_lag[0]], strict=True))
    near_zero = [
        pair for pair in pairs
        if all((value := r["measurement"]["candidate_shift_yx"]) is not None
               and np.linalg.norm(value) <= native.MAX_ZERO_SHIFT for r in pair)
    ]
    return dict(targets=len(pairs), candidate_near_zero_at_both=len(near_zero),
                candidate_near_zero_and_other_checks_clear_at_both=sum(
                    all(r["all_other_image_checks_clear"] for r in pair) for pair in near_zero))


def run(prior, study, reference, out):
    if out.exists():
        raise FileExistsError(out)
    (pilot_root, base), (matched_root, more), _, frozen = pilot.rows_for_run(prior, study)
    archive = json.loads(trex.checked(reference, tracks.ALIGNMENT_SHA))
    if not archive["research_only"] or archive["runtime_eligible"] or archive["final_test_used"]:
        raise ValueError("Expected frozen research alignment receipt")
    cameras = sorted(pilot.MAPS)
    roster = {}
    for lag in pilot.SPACINGS:
        roster[lag] = archive["rows"][str(lag)]
        for old, recent in zip(roster[lag], frozen["rows"][str(lag)], strict=True):
            if (any(old[k] != recent[k] for k in ("id", "previous_id", "camera", "age_s"))
                    or old["frozen"] != recent["predicates"]):
                raise ValueError("Unexpected pair selection or changed frozen image checks")

    @lru_cache(maxsize=16)
    def luma(lag, key):
        directory, index = (pilot_root, base) if lag == 3 else (matched_root, more)
        return frame_io.luma(frame_io.native_frame(directory, index[key]))

    @lru_cache(maxsize=48)
    def preparation(lag, key):
        return rim.prepare(luma(lag, key))

    all_rows, all_controls, summaries = {}, {}, {}
    for index, camera in enumerate(cameras):
        rows = {lag: [r for r in roster[lag] if r["camera"] == camera] for lag in pilot.SPACINGS}
        minutes, frames, identity = tracks.native_roster(prior, study, camera=camera)
        geometry, _ = pilot.load_geometry(prior / "trex/calibration", camera,
                                          [row for row, _ in frames.values()], identity)
        regions = rim.sectors(geometry)
        plates, same_minute = prepare_plates(minutes, frames)
        enrolled = rim.enroll(regions, plates)
        enrolled_same_minute = rim.enroll(regions, same_minute)
        fit_rows, controls = {}, {}
        anchor_ids = {key for minute in CALIBRATION_MINUTES for key in minutes[minute].values()}
        for lag, cases in rows.items():
            fit_rows[lag] = []
            for row in cases:
                target, old = row["id"], row["previous_id"]
                if lag != 3 and {target, old} & anchor_ids:
                    raise ValueError("Long-lag evaluation reuses a calibration exposure")
                result = rim.compare(preparation(lag, target), preparation(lag, old), regions, enrolled)
                fit_rows[lag].append(dict(id=target, previous_id=old, measurement=result,
                                          old_rim_supported=row["rim"]["shift_yx"] is not None,
                                          all_other_image_checks_clear=pilot.available(row["frozen"])))
        peer = cameras[(index + 1) % len(cameras)]
        peer_by_slot = {trex.nominal_slot(trex.utc(more[r["id"]]["utc"])): r["id"]
                        for r in roster[336] if r["camera"] == peer}
        for slot in pilot.CONTROL_SLOTS:
            key = minutes[20][slot]
            source, other = luma(336, key), luma(336, peer_by_slot[slot])
            for kind, now, old, expected in intervention_images(source, other, READOUT_SEED + slot):
                fit = rim.compare(rim.prepare(now), rim.prepare(old), regions, enrolled)
                controls.setdefault(kind, []).append(dict(slot=slot, expected_morphology=expected,
                                                          expected_candidate=expected, measurement=fit))
            shifted = ndimage.shift(source, (4., -3.), order=1, mode="nearest", prefilter=False)
            fit = rim.compare(rim.prepare(shifted), rim.prepare(source), regions, enrolled_same_minute)
            controls.setdefault("single_minute_calibration", []).append(
                dict(slot=slot, expected_morphology=(4., -3.), expected_candidate=None, measurement=fit))

        all_rows[camera] = fit_rows
        all_controls[camera] = controls
        checks = {kind: control_summary(values) for kind, values in controls.items()}
        summaries[camera] = dict(
            calibrated_sectors=len(regions), light_response_sectors=len(enrolled),
            within_minute_control_sectors=len(enrolled_same_minute),
            illumination_qualifiers={i: a.stats for i, a in enrolled.items()},
            real={lag: real_summary(values) for lag, values in fit_rows.items()},
            matched=matched_summary(fit_rows), controls=checks,
            failed_negative_controls=[kind for kind, results in checks.items()
                                      if results["candidate"]["false_support"]],
        )
    payload = dict(
        research_only=True, runtime_eligible=False, final_test_used=False, sites=summaries,
        inputs=dict(baseline_alignment=tracks.ALIGNMENT_SHA, pilot_manifest=trex.PILOT,
                    matched_manifest=pilot.MATCHED_MANIFEST,
                    skymaps={camera: pilot.MAPS[camera][2] for camera in cameras}),
        source_sha256=dict(estimator=sha256_file(rim.__file__), runner=sha256_file(__file__)),
        limitations="One archived date per camera. Calibration halves use disjoint frames from the same two "
                    "minutes. Affected adjacent rows can share those calibration exposures. A candidate "
                    "requires each exposure to match the calibration light-change signature. "
                    "A spatially varying detector response can imitate this signal without independent "
                    "dark and flat frames. Peripheral estimates cannot establish core registration, timing "
                    "or capture validity. Existing image vetoes remain in force.",
    )
    write_json(out, dict(payload, rows=all_rows, controls=all_controls))
    write_json(out.with_name(out.stem + "-summary.json"), payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "study", "reference", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
