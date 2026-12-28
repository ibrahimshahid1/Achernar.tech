"""Replay the guarded sky report and corrupted history on public E8 development folds."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from ml.coc.data import asset
from ml.data_pipeline.lenghu_bulk_dataset import filename_timestamp
from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_e8 as e8, coc_e8_summary as summary, coc_guarded as base
from ml.eval import coc_integrity as integrity, coc_motion as motion, coc_replay as replay
from ml.eval import coc_pair_evidence as evidence
from ml.eval import coc_risk_inputs as inputs, coc_sky_report as sky
from ml.train import coc_folds as folds, coc_nested as nested, coc_temporal as temporal

CAMERA = "LenghuSky-8"
NAMES = ("original", *inputs.REFERENCES[1:], "guarded")


def challenges(now, previous, human, record, link):
    if previous is None:
        return {}
    images = {
        "exact": now.rgb,
        "offset": (now.rgb + 3./255).clamp_max(1.),
        "shifted_copy": motion.translate(now.rgb, 1, 0),
        "affine": now.rgb*.82 + .065,
        "curve": now.rgb.pow(.75),
    }
    x = (torch.arange(128, dtype=torch.float32)-63.5)/48
    images["gradient"] = (now.rgb + .035*x).clamp(0, 1)
    shifted = torch.lerp(now.rgb, motion.translate(now.rgb, 1, 0), .45)
    images["subpixel"] = shifted
    tilt = torch.lerp(now.rgb, motion.translate(now.rgb, -1, 0), .28)
    tilt = torch.lerp(tilt, motion.translate(tilt, 0, 1), .33)
    images["two_axis_curve"] = (tilt.pow(.82)+.025*x[:, None]+.018*x).clamp(0, 1)
    y, x = torch.meshgrid(torch.arange(128)-63.5, torch.arange(128)-63.5, indexing="ij")
    radius = torch.hypot(x, y)
    images["local_shift"] = torch.lerp(
        previous.rgb, motion.translate(previous.rgb, 2, -1),
        ((22.-torch.hypot(x+20, y-17))/9).clamp(0, 1))
    images["annulus_shift"] = torch.lerp(
        previous.rgb, motion.translate(previous.rgb, 2, 1),
        ((46.-radius)/4).clamp(0, 1)*((radius-27.)/6).clamp(0, 1))
    with Image.open(asset(human, record["image"])) as img:
        for q in (55, 85):
            images[f"jpeg{q}"] = integrity.reencode(img.convert("RGB"), q)
    for label, x in motion.scenarios(previous.rgb[None]):
        if label != "clean":
            images[label] = x[0]
    # Score the image-only veto separately. If the tensor changed after
    # ingestion, payload verification must also refuse every substitution.
    outcomes = {}
    for key, image in images.items():
        bad = replace(previous, rgb=image)
        outcomes[key] = sky.reason(now, bad, previous.identifier)
        if outcomes[key] == "paired" and link is not None and link.matches(now, bad):
            raise ValueError("Accepted a substituted history payload")
    return outcomes


def metadata(name, image, prior, entry, mask):
    now = base.Exposure(name, CAMERA, mask, filename_timestamp(name), image)
    expected = entry["previous_id"] if entry else None
    previous = (base.Exposure(expected, CAMERA, entry["mask_id"], filename_timestamp(expected), prior)
                if expected else None)
    return now, previous, expected


def reference(human, source, record, prior, mask):
    """Decode only after independent checks against both immutable manifests."""
    if not prior or not mask:
        return None
    a, b = record["sample_id"], prior["previous_id"]
    if (filename_timestamp(a) - filename_timestamp(b)).total_seconds() != prior["seconds"]:
        raise ValueError("Manifest age changed")
    return evidence.Link(
        evidence.Capture.from_index(a, CAMERA, mask, filename_timestamp(a),
                                    asset(human, record["image"]).read_bytes(), record["image_sha256"]),
        evidence.Capture.from_index(b, CAMERA, prior["mask_id"], filename_timestamp(b),
                                    asset(source, "images/"+b+".jpg").read_bytes(), prior["sha256"]))


@torch.inference_mode()
def replay_fold(human, source, history, masks, assignments, runs, seed, fold, challenge):
    split = folds.partition(human, fold)
    model, _, checkpoint = e8.fold_model(runs, split, seed)
    data = folds.dataset(human, split["evaluation"])
    folder = replay.trial_folders(runs, seed)[fold]
    trial, heads = replay.load_controls(folder, seed, fold, checkpoint, nested.HEADS)
    frames = []
    for batch, x, age, targets in replay.native_batches(data, human, source, history, model, trial["frames"]):
        raw = replay.control_scores(x, age, heads)
        single = sky.current_only(heads["weighted_current"], batch["image"], raw["original"])
        if single is None or not torch.equal(single[age>0], raw["weighted_current"][age>0]):
            raise ValueError("Matched current-only head depends on its placeholder history")
        for i, (record, ref, keep, truth) in enumerate(targets):
            name = record["sample_id"]
            mask = assignments[name]
            now, previous, expected = metadata(name, batch["image"][i], x[i, temporal.CURRENT+3:temporal.CURRENT+6],
                                                history[name], mask)
            roi = sky.CameraMask(CAMERA, mask, masks[mask]) if mask else None
            link = reference(human, source, record, history[name], mask)
            status = sky.verified_reason(now, previous, expected, link)
            if status == "unverified_payload" and mask is not None:
                raise ValueError("Unexpected mismatch in trusted development data")
            if status == "paired" and not sky.verified_area(now, roi):
                status = "unverified_geometry"
            original, refined = raw["original"][i], raw["weighted_temporal"][i]
            # The historical heads are scored in their frozen 16-frame batch
            # shape. The guard only chooses which tensor may supply a label.
            labels, report = sky.summarize(now, roi, original, refined, status, single[i])
            fixed = None
            counts = {}
            for key, output in zip(("original", *nested.HEADS), inputs.REFERENCES, strict=True):
                current = replay.native_scores(raw[key], i, keep)
                counts[output] = ref["counts"][output]
                fixed = replay.checked_counts(current, truth, counts[output], fixed)
            chosen = labels[keep].numpy()
            counts["guarded"] = np.bincount(3*truth + chosen, minlength=9).tolist()
            selected = inputs.REFERENCES[-1] if status == "paired" else inputs.REFERENCES[1]
            if not np.array_equal(fixed, chosen == 2) or (int(age[i]) > 0 and counts["guarded"] != counts[selected]):
                raise ValueError("Original mask or guarded route changed")
            if not int(age[i]):
                independent = e8.classify(replay.native_scores(single, i, keep), truth, fixed)[1]
                if counts["guarded"] != independent:
                    raise ValueError("Missing-history fallback failed to reproduce")
            stress = challenges(now, previous, human, record, link) if challenge else {}
            frames.append(dict(name=name, group=record["split_group"], seed=seed, fold=fold,
                               age=int(age[i]), counts=counts, stress=stress, **report))
    return frames, sha256_file(folder / "trial.json")


def compare(rows):
    tables = {}
    for seed in sorted({r["seed"] for r in rows}):
        sample = [r for r in rows if r["seed"] == seed]
        cm = np.array([[r["counts"][k] for k in NAMES] for r in sample]).sum(0)
        metrics = summary.metrics(cm)
        tables[str(seed)] = {name: {k: summary.finite(v[i]) for k, v in metrics.items()}
                             for i, name in enumerate(NAMES)}
    return tables


def study(human, source, database, runs):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    records, _, history = nested.context(human, source, database)
    assignments, masks = inputs.geometry(database, history)
    frames, checksums = [], {}
    routes = {}
    for seed in folds.SEEDS:
        for fold in range(folds.FOLDS):
            group, checksum = replay_fold(human, source, history, masks, assignments, runs, seed, fold,
                                          seed == folds.SEEDS[0])
            checksums[f"{seed}-{fold}"] = checksum
            for r in group:
                if routes.setdefault(r["name"], r["history"]) != r["history"]:
                    raise ValueError("History eligibility depended on a model seed")
            frames.extend(group)
            print(seed, fold, len(frames), flush=True)
    if len(routes) != len(records) or len(frames) != len(records)*len(folds.SEEDS):
        raise ValueError("Incorrect replay cohort")
    stress = {}
    for r in frames:
        for arm, status in r["stress"].items():
            stress.setdefault(arm, Counter())[status] += 1
    kept = [r for r in frames if r["report"]["estimate"] is not None]
    return dict(runtime_eligible=False, dev_only=True, final_test_used=False, trials=checksums,
                versions={Path(m).name: sha256_file(Path(m)) for m in
                          (__file__, sky.__file__, base.__file__, integrity.__file__, motion.__file__,
                           evidence.__file__)},
                routes=dict(Counter(routes.values())), stress=stress, reports=len(kept),
                reasons=dict(Counter(k for r in frames for k in r["report"]["abstain"])),
                overall=compare(frames), accepted=compare(kept), frames=frames)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("human", "source", "database", "runs", "out"):
        cli.add_argument("--"+name, type=Path, required=True)
    args = cli.parse_args()
    result = study(args.human, args.source, args.database, args.runs)
    with args.out.open("x") as f:
        json.dump(result, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
