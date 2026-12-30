"""Private retrospective TREx comparison at two fixed nominal archive spacings."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import timedelta
import json
from pathlib import Path

import torch

from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval import coc_external as external, coc_trex as trex
from ml.eval import coc_trex_cadence as cadence, coc_trex_replay as replay, coc_trex_timing as timing

PILOT_PROVENANCE = "1ed8a21c44ccaa1d7ba0ad1967ef218935118c4bac179907b32a79fbfba3c585"
# Spacings, in nominal 3 s slots. A measured age never selects a different slot.
OFFSETS = {336: 112, 1200: 400}
STATIONS = {
    "gill_rgb-04": trex.utc("2024-01-01T06:20:00Z"),
    "atha_rgb-07": trex.utc("2024-02-08T06:20:00Z"),
    "rabb_rgb-06": trex.utc("2024-12-09T06:20:00Z"),
}
MINUTES = (0, 14, 15, 20)


def source_paths():
    for camera, target in STATIONS.items():
        for minute in MINUTES:
            prefix = f"{target:%Y%m%d}_06{minute:02d}"
            yield f"{target:%Y/%m/%d}/{camera}/ut06/{prefix}_{camera}_full.h5"


def slot_index(records):
    index = {}
    for row in records:
        stamp = trex.utc(row["utc"])
        slot = trex.nominal_slot(stamp)
        key = row["camera"], stamp.replace(second=0, microsecond=0) + timedelta(
            seconds=slot * trex.CADENCE_SECONDS)
        if key in index:
            raise ValueError("Duplicate nominal acquisition slot")
        index[key] = row["id"]
    return index


def opportunities(index, stations):
    """Keep the full target grid even when any requested acquisition is absent."""
    for camera, minute in stations.items():
        for slot in range(trex.SLOTS):
            nominal = minute + timedelta(seconds=slot * trex.CADENCE_SECONDS)
            target = index.get((camera, nominal))
            yield dict(camera=camera, nominal=trex.iso(nominal), id=target, previous={
                spacing: index.get((camera, nominal - timedelta(seconds=offset * trex.CADENCE_SECONDS)))
                for spacing, offset in OFFSETS.items()
            })


def verify_prior(pilot, provenance, records):
    old = json.loads(trex.checked(pilot / "provenance.json", PILOT_PROVENANCE))
    old_records = json.loads(trex.checked(pilot / "manifest.json", trex.PILOT))
    if old["stations"] != provenance["stations"]:
        raise ValueError("Camera identity changed since IBR-123")
    old_sources = {r["path"]: r for r in old["sources"]}
    same_sources = {r["path"] for r in provenance["sources"] if r["path"] in old_sources}
    if len(same_sources) != 6 or any(r != old_sources[r["path"]] for r in provenance["sources"]
                                    if r["path"] in same_sources):
        raise ValueError("An existing raw minute changed")
    old_by_id = {r["id"]: r for r in old_records if r["source"] in same_sources}
    rebuilt = {r["id"]: r for r in records if r["source"] in same_sources}
    fields = ("camera", "utc", "png_sha256", "rgb_sha256", "source", "source_index")
    if (old_by_id.keys() != rebuilt.keys() or any(
            any(r[k] != old_by_id[name][k] for k in fields) for name, r in rebuilt.items())):
        raise ValueError("An existing target or 1200 s ancestor pixel payload changed")
    return len(rebuilt)


def known_age(row, spacing):
    age = row["age"]
    if age is not None and abs(age - spacing) > 2 * trex.MAX_SLOT_JITTER_SECONDS:
        raise ValueError("Elapsed age contradicts the matched nominal slots")
    return age


def pair_details(row, spacing, frames, support):
    age = known_age(row, spacing)
    past = frames.get(row["previous_id"])
    now = frames[row["id"]]
    return dict(previous_id=row["previous_id"], age=age, content=row["content"],
                model_luma_residual_8bit=cadence.residual(now.rgb, past.rgb) if past is not None else None,
                support_episodes={radius: timing.supported_episodes(age, support, radius) if age is not None else 0
                                  for radius in timing.RADII})


def pair_summary(rows, spacing):
    missing = sum(r["id"] is None for r in rows)
    views = [r["pairs"][spacing] for r in rows if r["id"] is not None]
    pairs = [v for v in views if v["age"] is not None]
    return dict(
        targets=len(rows), missing_target_slot=missing, missing_history_slot=len(views)-len(pairs),
        clock_pairs=len(pairs), content_checks=dict(Counter(v["content"] for v in pairs)),
        elapsed_seconds=timing.describe([v["age"] for v in pairs]),
        model_luma_residual_8bit=timing.describe([v["model_luma_residual_8bit"] for v in pairs]),
        fit_supported={radius: sum(v["support_episodes"][radius] >= timing.MIN_EPISODES for v in pairs)
                       for radius in timing.RADII},
        content_and_fit_supported={radius: sum(
            v["content"] == "paired" and v["support_episodes"][radius] >= timing.MIN_EPISODES for v in pairs
        ) for radius in timing.RADII},
    )


def summarize(rows):
    available = [r for r in rows if r["id"] is not None and
                 all(r["pairs"][spacing]["age"] is not None for spacing in OFFSETS)]
    comparable = [r["scores"] for r in available if None not in r["scores"].values()]
    effects = {}
    for name, left, right in (
        ("real_1200_minus_real_336", "real_1200", "real_336"),
        ("age_change_on_336_pixels", "336_pixels_at_1200_age", "real_336"),
        ("age_change_on_1200_pixels", "real_1200", "1200_pixels_at_336_age"),
        ("pixel_change_at_336_age", "1200_pixels_at_336_age", "real_336"),
        ("pixel_change_at_1200_age", "real_1200", "336_pixels_at_1200_age"),
        ("real_336_minus_current", "real_336", "current"),
        ("real_1200_minus_current", "real_1200", "current"),
    ):
        delta = [(r[left]-r[right])*100 for r in comparable]
        effects[name] = dict(signed_pp=timing.describe(delta), absolute_pp=timing.describe([abs(x) for x in delta]))
    return dict(all_targets={spacing: pair_summary(rows, spacing) for spacing in OFFSETS},
                both_histories_present=len(available), both_histories_scored=len(comparable),
                common_targets={spacing: pair_summary(available, spacing) for spacing in OFFSETS},
                common_score_changes=effects)


@torch.inference_mode()
def run(raw, roster, pilot, prior, legacy, fit, registered, out):
    if out.exists():
        raise FileExistsError(out)
    if roster.read_text().splitlines() != list(source_paths()):
        raise ValueError("Roster differs from the frozen matched design")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir()
    decoded = out / "pilot"
    provenance = trex.export(raw, roster, decoded)
    records = json.loads(trex.checked(decoded / "manifest.json", provenance["manifest_sha256"]))
    verified_old = verify_prior(pilot, provenance, records)
    ref = json.loads(trex.checked(prior, timing.TREX_REFERENCE))
    if (ref["manifest"] != trex.PILOT or ref["code"] != sha256_file(replay.__file__)
            or ref["common"] != sha256_file(external.__file__) or ref["final_test_used"]):
        raise ValueError("Wrong 1200 s replay")
    expected = {r["id"]: r for r in ref["rows"]["lag1200_probe"]}
    support, _ = timing.fit_support(fit, legacy / "ibr94-source" / "manifest.json", registered)
    frames, index = replay.captures(decoded, records)
    targets = list(opportunities(slot_index(records), STATIONS))
    present = [row for row in targets if row["id"] is not None]
    if set(expected) != {row["id"] for row in present}:
        raise ValueError("The matched targets and prior 1200 s target roster differ")
    for row in present:
        row["pairs"], row["seeds"] = {}, {}
    for spacing in OFFSETS:
        inspected = replay.examine({r["id"]: r["previous"][spacing] for r in present}, frames, index)
        for row, pair in zip(present, inspected, strict=True):
            if row["id"] != pair["id"]:
                raise ValueError("Candidate order changed")
            row["pairs"][spacing] = pair_details(pair, spacing, frames, support)
            if spacing == 1200 and any(pair[k] != expected[row["id"]][k] for k in
                                        ("previous_id", "age", "camera", "content")):
                raise ValueError("Failed to reproduce the existing 1200 s matched pair")

    relevant = {r["id"] for r in present}
    relevant.update(v for r in present for v in r["previous"].values() if v is not None)
    for seed in external.TRIALS:
        model, heads, identity = external.load(legacy, seed)
        if identity not in ref["models"]:
            raise ValueError("Unexpected frozen trial")
        logits = {}
        for name in sorted(relevant):
            base, current = external.current(model, heads, frames[name].rgb[None])
            logits[name] = base[0], current[0]
        for row in present:
            name = row["id"]
            base, current = logits[name]
            views = dict(current=current)
            for spacing in OFFSETS:
                pair = row["pairs"][spacing]
                past = pair["previous_id"]
                if past is None:
                    continue
                head = heads["weighted_temporal"]
                args = (head, frames[name].rgb, base, frames[past].rgb, logits[past][0])
                views[f"real_{spacing}"] = replay.probe(*args, pair["age"])
                other = 1200 if spacing == 336 else 336
                other_age = row["pairs"][other]["age"]
                if other_age is not None:
                    views[f"{spacing}_pixels_at_{other}_age"] = replay.probe(*args, other_age)
            counts = external.counts(base, **views)[str(external.PRIMARY)]
            old = expected[name]["seeds"][str(seed)]
            if (any(counts[field] != old[field] for field in ("visible", "support"))
                    or any(counts["cloud"].get(new) != old["cloud"].get(key) for new, key in
                           (("original", "original"), ("current", "current"), ("real_1200", "temporal")))):
                raise ValueError("Failed to reproduce a frozen raw 1200 s cloud count")
            row["seeds"][seed] = counts
        print("TREx matched", seed, len(logits), flush=True)
    for row in present:
        row["scores"] = external.ensemble(row.pop("seeds"))

    write_json(out / "matched.json", dict(
        runtime_eligible=False, dev_only=True, labels_used=False, final_test_used=False, report=ref["report"],
        nominal_slot_offsets=OFFSETS, verified_old_frames=verified_old,
        station_nights=len(STATIONS), mask_radius=external.PRIMARY, models=ref["models"],
        sources=dict(pilot=trex.PILOT, pilot_provenance=PILOT_PROVENANCE,
                     frozen_replay=timing.TREX_REFERENCE, matched_manifest=provenance["manifest_sha256"],
                     roster=sha256_file(roster), code=sha256_file(__file__), fit_split=timing.SPLIT_SHA,
                     fit_history=timing.MANIFEST_SHA, registered_dev=timing.REGISTERED),
        aggregate=summarize(targets),
        stations={cam: summarize([row for row in targets if row["camera"] == cam]) for cam in STATIONS},
        rows=targets,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("raw", "roster", "pilot", "prior", "legacy", "fit", "registered", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
