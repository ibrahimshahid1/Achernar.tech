"""TREx RGB pilot. Separate immediate history from a downsampled, offline lag probe."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import timedelta
import json
from pathlib import Path
from statistics import median

import torch

from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval import coc_external as external, coc_guarded as guarded, coc_pair_evidence as evidence
from ml.eval import coc_sky_report as sky, coc_trex as trex
from ml.eval.coc_trex import PILOT, checked
from ml.train import coc_temporal as temporal


def schedule(rows):
    """Authenticate adjacency by camera/clock. Never bridge gaps in the normal stream."""
    latest, offsets = {}, {}
    adjacent, spaced = {}, {}
    for row in rows:
        name, cam, stamp = row["id"], row["camera"], trex.utc(row["utc"])
        if name in adjacent:
            raise ValueError("Repeated TREx ID")
        minute = stamp.replace(second=0, microsecond=0)
        slot = trex.nominal_slot(stamp)
        nominal = minute + timedelta(seconds=slot*trex.CADENCE_SECONDS)
        expected, sequence = None, name
        if cam in latest:
            when, last = latest[cam]
            elapsed = (nominal - when).total_seconds()
            if elapsed <= 0:
                raise ValueError("Unordered frame")
            if elapsed == trex.CADENCE_SECONDS:
                expected, sequence = last["id"], last["sequence"]
        if (row["previous_id"], row["sequence"]) != (expected, sequence):
            raise ValueError("Incorrect immediate predecessor or sequence")
        adjacent[name] = expected
        latest[cam] = nominal, row
        # Compare exactly the same 06:20 targets with the same within-minute
        # slot at 06:00. This is NOT an eligible production predecessor.
        earlier = offsets.get((cam, minute - timedelta(minutes=20), slot))
        if minute.hour == 6 and minute.minute == 20 and earlier:
            prev_stamp, prev_id = earlier
            if abs((stamp-prev_stamp).total_seconds() - 1200) > 1.5:
                raise ValueError("Unexpected downsampled cadence")
            spaced[name] = prev_id
        if (cam, minute, slot) in offsets:
            raise ValueError("Duplicated TREx minute slot")
        offsets[cam, minute, slot] = stamp, name
    return {"immediate": adjacent, "lag1200_probe": spaced}


def captures(pilot, rows):
    exposures, index = {}, {}
    for row in rows:
        name, cam = row["id"], row["camera"]
        raw = checked(pilot / row["path"], row["png_sha256"])
        rgb = external.decode(raw, (553, 480), "PNG")
        geometry = "trex-2024-center480-" + cam
        stamp = trex.utc(row["utc"])
        # Seal payload identities at ingestion, before assembling any pair.
        index[name] = evidence.Capture(name, cam, geometry, stamp.isoformat(), evidence.pixels(rgb))
        exposures[name] = guarded.Exposure(name, cam, geometry, stamp, rgb)
    return exposures, index


def examine(roster, exposures, index):
    """The image checks can reject a pair even when both payloads are authentic."""
    results = []
    for name, prior in roster.items():
        now, previous = exposures[name], exposures.get(prior)
        link = evidence.Link(index[name], index[prior]) if prior else None
        status = sky.verified_reason(now, previous, prior, link)
        if status in {"unverified_payload", "incompatible_camera", "incompatible_clock", "invalid_age"}:
            raise ValueError(f"Unexpected history violation: {status}")
        if sky.verified_area(now, None):
            raise ValueError("External pilot must remain outside camera registration")
        results.append(dict(id=name, previous_id=prior, camera=now.camera, content=status,
                            age=(now.captured-previous.captured).total_seconds() if previous else None,
                            operational_history="unverified_geometry" if status == "paired" else status,
                            seeds={}))
    return results


def probe(head, current, original, prior, past, age):
    features = temporal.features(current[None], original[None], prior[None], past[None],
                                 current.new_tensor([age]))
    return head(features.permute(0, 2, 3, 1))[0].permute(2, 0, 1)


def compare(rows):
    pairs = [r for r in rows if r["age"] is not None]
    changes = [100*abs(r["scores"]["temporal"]-r["scores"]["current"]) for r in pairs
               if None not in r["scores"].values()]
    return dict(frames=len(rows), candidates=len(pairs),
                history_checks=dict(Counter(r["content"] for r in rows)),
                operational_history=dict(Counter(r["operational_history"] for r in rows)),
                elapsed_range_s=[min(r["age"] for r in pairs), max(r["age"] for r in pairs)] if pairs else None,
                paired_scores=len(changes), any_change=sum(v > 0 for v in changes),
                median_absolute_change_pp=median(changes) if changes else None,
                max_absolute_change_pp=max(changes, default=None),
                blocked_over_30pct_all_seeds=sum(r["blocked_seeds"] == 3 for r in rows))


@torch.inference_mode()
def run(pilot, legacy, out):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    records = json.loads(checked(pilot / "manifest.json", PILOT))
    plans = schedule(records)
    frames, index = captures(pilot, records)
    probes = {k: examine(plan, frames, index) for k, plan in plans.items()}
    if (len(frames) != 240 or len(probes["lag1200_probe"]) != 60
            or sum(v is not None for v in plans["immediate"].values()) != 231):
        raise ValueError("Incomplete TREx roster")
    identities = []
    for seed in external.TRIALS:
        model, heads, identity = external.load(legacy, seed)
        identities.append(identity)
        logits = {}
        for name, now in frames.items():
            original, corrected = external.current(model, heads, now.rgb[None])
            logits[name] = original[0], corrected[0]
        for rows in probes.values():
            for r in rows:
                name, prior = r["id"], r["previous_id"]
                orig, single = logits[name]
                if prior is None:
                    # No raw temporal comparison exists at sequence starts.
                    timed = single
                else:
                    timed = probe(heads["weighted_temporal"], frames[name].rgb, orig,
                                  frames[prior].rgb, logits[prior][0], r["age"])
                # Even rejected authenticated pairs get a separately tagged probe.
                # It may not feed the content-screened estimate or a live report.
                r["seeds"][seed] = external.counts(orig, current=single, temporal=timed)[str(external.PRIMARY)]
        print("TREx", seed, len(logits), flush=True)

    summaries = {}
    for key, rows in probes.items():
        for row in rows:
            row["scores"] = external.ensemble(row["seeds"])
            row["blocked_seeds"] = sum((v["support"]-v["visible"])*10 > 3*v["support"]
                                       for v in row["seeds"].values())
            if row["previous_id"] is None:
                row["scores"]["temporal"] = None
                for view in row["seeds"].values():
                    del view["cloud"]["temporal"]
            if key == "immediate":
                arm = "temporal" if row["content"] == "paired" else "current"
                row["content_screened_score"] = row["scores"][arm]
            else:
                row["operational_history"] = "probe_only"
        summaries[key] = dict(all=compare(rows), stations={
            cam: compare([r for r in rows if r["camera"] == cam])
            for cam in sorted({r["camera"] for r in rows})})
    matched = set.intersection(*(
        {r["id"] for r in rows if r["previous_id"] and None not in r["scores"].values()}
        for rows in probes.values()
    ))
    summaries["same_targets"] = {
        name: compare([r for r in rows if r["id"] in matched]) for name, rows in probes.items()
    }
    write_json(out, dict(runtime_eligible=False, final_test_used=False, research_only=True,
                         report=sky.report(None), registration="absent",
                         mask_radius=external.PRIMARY, manifest=PILOT, models=identities,
                         code=sha256_file(__file__), common=sha256_file(external.__file__),
                         diagnostic="Pre-veto change, not error. The 1200 s probe is never a live predecessor.",
                         summary=summaries, rows=probes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pilot", "legacy", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    run(**vars(parser.parse_args()))
