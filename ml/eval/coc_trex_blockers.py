"""Audit each frozen TREx content predicate on verified retrospective pairs."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path

import numpy as np
import torch

from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval import coc_external as external, coc_sky_report as sky, coc_trex as trex
from ml.eval import coc_trex_matched as matched, coc_trex_replay as replay, coc_trex_timing as timing

TIMING_RECEIPT = "522f6cfd30062c4248f255617acd19bcfa81ff4859cf626f694fd407339ed846"
MATCHED_RECEIPT = "bf61abf054440f93e2c879c09e1fbe06a123ddc4ce94d2770639f9cfb63b0864"
MATCHED_PROVENANCE = "b07cc4908cc5b46d81259ad7259e54b9b1a29bfcc819dae9dad475258eb95b08"
FROZEN_SOURCES = {
    sky: "6424020a06e45ed4684d6d9ca72da72bc6f6a0bc4757636955949aaf7026a227",
    sky.base: "a81b04714fb8a11b80c7c403805bfa96a655624e02326aea4b3f37826086664e",
    sky.integrity: "25aafa08858d9988f559b475bdb88844f86bc5edfcdae079076326017b7d0e4c",
    sky.motion: "0f7af15516e899fce5aae25dcb5e32edc74a761bb430aa4ba24d2fff95bfb886",
    sky.evidence: "0f13cf58bfeccaca206c5665ae97893db0478eafcc21f5f2cbe18a79817c983b",
    sky.temporal: "873cbea5ac633397a21550815c3fc3a2b98347a2c92d77d535d5fe84633850b2",
    trex: "44a162d0ff4e3cdf7ece5407a0db7764c81edd78c551375a36f56f3c9cff1a12",
}
CHECKS = ("exact_duplicate", "luma_support", "initial_duplicate", "outer_alignment",
          "smoothed_duplicate", "core_alignment", "response")
DUPLICATE_CHECKS = ("initial_duplicate", "smoothed_duplicate")


def read_receipt(path, digest):
    return json.loads(trex.checked(path, digest))


def image_checks(current, previous, exact_duplicate):
    """Evaluate all predicates on identical model-grid pixels and thresholds."""
    initial = sky.integrity.screen(current, previous)
    alignment = sky.motion.estimate(current, previous)
    smoothed = sky.smoothed_copy(current, previous)
    core = sky.core_shift(current, previous)
    try:
        distance = sky.evidence.response_distance(current, previous)
    except (FloatingPointError, np.linalg.LinAlgError):
        distance = None
    if distance is None or not isfinite(distance):
        distance, response = None, "unverified_response"
    else:
        response = "response_copy" if distance <= 1.5 else None
    if not alignment["supported"]:
        outer = "unverified_alignment"
    else:
        outer = "misaligned" if alignment["dx"] or alignment["dy"] else None
    core_reason = "unverified_core" if core is None else "core_misaligned" if core != (0, 0) else None
    return dict(
        predicates=dict(zip(CHECKS, (
            "duplicate" if exact_duplicate else None,
            "insufficient_pixels" if initial == "insufficient_pixels" else None,
            "unverified_initial_duplicate" if initial == "insufficient_pixels" else initial,
            outer, "near_duplicate" if smoothed else None, core_reason, response,
        ), strict=True)),
        outer_alignment=alignment, core_shift=core, response_distance_dn=distance,
    )


def first_decision(predicates, omit=()):
    return next((predicates[name] for name in CHECKS if name not in omit and predicates[name]), "paired")


def inspect(row, frames, index):
    name, predecessor = row["id"], row["previous_id"]
    now, prior = frames[name], frames[predecessor]
    status = sky._metadata(now, prior, predecessor)
    link = sky.evidence.Link(index[name], index[predecessor])
    age = (now.captured - prior.captured).total_seconds()
    if (status not in ("paired", "duplicate") or not link.matches(now, prior)
            or now.camera != row["camera"] or age != row["age"]):
        raise ValueError(f"Unverified capture pair {name}")
    audit = image_checks(now.rgb, prior.rgb, exact_duplicate=status == "duplicate")
    observed = first_decision(audit["predicates"])
    if observed != sky.verified_reason(now, prior, predecessor, link) or observed != row["content"]:
        raise ValueError(f"Failed to reproduce frozen content decision for {name}")
    return dict(id=name, previous_id=predecessor, camera=now.camera, age_s=age,
                first_decision=observed, **audit)


def summarize(rows):
    predicates = [r["predicates"] for r in rows]
    patterns = Counter(" + ".join(k for k in CHECKS if row[k]) or "all_clear" for row in predicates)
    reasons = {k: dict(Counter(row[k] or "pass" for row in predicates)) for k in CHECKS}

    def clear(omit=()):
        return sum(first_decision(row, omit) == "paired" for row in predicates)

    both = DUPLICATE_CHECKS
    return dict(
        pairs=len(rows),
        first_decisions=dict(Counter(r["first_decision"] for r in rows)),
        independent_checks=reasons, joint_vetoes=dict(patterns),
        image_clear=dict(
            frozen=clear(),
            skip_initial_duplicate=clear(("initial_duplicate",)),
            skip_both_near_duplicates=clear(both),
            skip_only={check: clear((check,)) for check in CHECKS},
            skip_both_near_duplicates_and_one_other={
                check: clear((*both, check)) for check in CHECKS if check not in both
            },
        ),
    )


def source_rows(timed, extended, frozen, records, extra_records):
    schedules = replay.schedule(records)
    history = {key: {row["id"]: row for row in rows} for key, rows in timed["rows"].items()}
    for label, schedule in schedules.items():
        if set(history[label]) != set(schedule):
            raise ValueError("Timing target roster changed")
        base = {row["id"]: row for row in frozen["rows"][label]}
        for name, prior in schedule.items():
            row = history[label][name]
            if prior != row["previous_id"] or any(row[k] != base[name][k] for k in ("camera", "age", "content")):
                raise ValueError("Timing pair differs from archive or frozen replay")
    immediate = [history["immediate"][name] for name, prior in schedules["immediate"].items() if prior]
    grid = matched.opportunities(matched.slot_index(extra_records), matched.STATIONS)
    long = {spacing: [] for spacing in matched.OFFSETS}
    for opportunity, receipt in zip(grid, extended["rows"], strict=True):
        if (any(receipt[k] != opportunity[k] for k in ("id", "camera", "nominal"))
                or receipt["previous"] != {str(k): v for k, v in opportunity["previous"].items()}):
            raise ValueError("Matched target or nominal predecessor slot changed")
        for spacing, prior in opportunity["previous"].items():
            pair = receipt["pairs"][str(spacing)]
            if prior is None or prior != pair["previous_id"] or matched.known_age(pair, spacing) is None:
                raise ValueError("Unexpected matched history slot")
            row = dict(id=receipt["id"], camera=receipt["camera"], **pair)
            if spacing == 1200 and any(row[k] != history["lag1200_probe"][row["id"]][k]
                                       for k in ("previous_id", "age", "camera", "content")):
                raise ValueError("Matched 1200 s pair differs from the timing receipt")
            long[spacing].append(row)
    if len(immediate) != 231 or any(len(rows) != 60 for rows in long.values()):
        raise ValueError("Incomplete TREx pair roster")
    return {3: immediate, **long}


@torch.inference_mode()
def run(pilot, matched_pilot, timing_receipt, matched_receipt, frozen_replay, out):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    sources = {Path(m.__file__).name: sha256_file(m.__file__) for m in FROZEN_SOURCES}
    if any(sources[Path(m.__file__).name] != digest for m, digest in FROZEN_SOURCES.items()):
        raise ValueError("Frozen image guard source changed")
    timed = read_receipt(timing_receipt, TIMING_RECEIPT)
    extended = read_receipt(matched_receipt, MATCHED_RECEIPT)
    frozen = read_receipt(frozen_replay, timing.TREX_REFERENCE)
    manifest = extended["sources"]["matched_manifest"]
    provenance = read_receipt(matched_pilot / "provenance.json", MATCHED_PROVENANCE)
    records = read_receipt(pilot / "manifest.json", trex.PILOT)
    extra_records = read_receipt(matched_pilot / "manifest.json", manifest)
    if (any(d["runtime_eligible"] or d["final_test_used"] for d in (timed, extended, frozen))
            or timed["inputs"]["trex_manifest"] != trex.PILOT or extended["sources"]["pilot"] != trex.PILOT
            or frozen["manifest"] != trex.PILOT or provenance["manifest_sha256"] != manifest
            or timed["inputs"]["trex_reference"] != timing.TREX_REFERENCE
            or extended["sources"]["frozen_replay"] != timing.TREX_REFERENCE
            or frozen["code"] != sha256_file(replay.__file__) or frozen["common"] != sha256_file(external.__file__)
            or timed["inputs"]["code"] != sha256_file(timing.__file__)
            or extended["sources"]["code"] != sha256_file(matched.__file__)
            or matched.verify_prior(pilot, provenance, extra_records) != extended["verified_old_frames"]):
        raise ValueError("Receipt sources or shared payloads changed")
    sources.update({Path(m.__file__).name: sha256_file(m.__file__) for m in (replay, external, timing, matched)})
    pairs = source_rows(timed, extended, frozen, records, extra_records)
    base = replay.captures(pilot, records)
    recent = replay.captures(matched_pilot, extra_records)
    rows = {spacing: [inspect(r, *(base if spacing == 3 else recent)) for r in roster]
            for spacing, roster in pairs.items()}
    stations = sorted(matched.STATIONS)
    write_json(out, dict(
        offline_only=True, runtime_eligible=False, final_test_used=False, code=sha256_file(__file__),
        input_sha256=dict(sources=sources, timing_receipt=TIMING_RECEIPT, matched_receipt=MATCHED_RECEIPT,
                          frozen_replay=timing.TREX_REFERENCE, pilot_manifest=trex.PILOT,
                          matched_manifest=manifest, matched_provenance=MATCHED_PROVENANCE),
        scope="Image predicates only. Eligibility, payload and slot verification are held fixed. "
              "The nominal 336 s and 1200 s intervals are retrospective.",
        summary={spacing: dict(all=summarize(items), stations={
            camera: summarize([r for r in items if r["camera"] == camera]) for camera in stations
        }) for spacing, items in rows.items()},
        rows=rows,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "matched_pilot", "timing_receipt", "matched_receipt", "frozen_replay", "out"):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    run(**vars(parser.parse_args()))
