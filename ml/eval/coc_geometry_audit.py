"""Replay COC checkpoints on Lenghu validation, stratifying errors by camera mask.

Uses the producer's exact sample-ID lookup, never a nearest time or calendar
guess. Content masks partition the original labeled pixels for diagnosis only.
There is no cropping, relabeling, teacher inference or change to the scores.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np
import torch

from ml.coc import CLASS_NAMES, IGNORE_INDEX
from ml.coc.audit_public_validation import load_validation, sha256
from ml.coc.checkpoint import load_checkpoint

ZONES = ("outside", "edge", "interior")
CONFIDENT = "confident_contamination_to_sky_pixels"

# Frozen against the 150 validation rows (in adapter order), verified
# separately by exact-ID lookup and zero-shift image registration.
ASSIGNMENTS = "e6347700fc4099d7f9a85816bf011b53747cafda4e85af249d58766e068e7d5a"
MASKS = "173f1ffabb91963b81d45405346534b53207aaba00a09d24d72f3437e4e504ef"


def check_geometry(cases, masks_sha256):
    assignments = hashlib.sha256(json.dumps(cases, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if assignments != ASSIGNMENTS or masks_sha256 != MASKS:
        raise ValueError("Unverified validation geometry assignment or content masks")
    return assignments


def content_zones(mask):
    """A one-tile inner boundary, with an eight-connected neighborhood.

    Each producer tile covers 8x8 release pixels or 2x2 model pixels.
    """
    if mask.shape != (64, 64) or mask.dtype != np.uint8 or not np.isin(mask, [0, 1]).all():
        raise ValueError("Invalid producer content mask")
    active = mask.astype(bool)
    padded = np.pad(active, 1, constant_values=False)
    inside = np.logical_and.reduce([padded[y:y+64, x:x+64] for y in range(3) for x in range(3)])
    return (mask + inside.astype(np.uint8)).repeat(2, 0).repeat(2, 1)


def map_geometry(rows, bulk):
    """Validate every exact lookup before any model is evaluated."""
    if not rows or any(row["split"] != "validation" for row in rows):
        raise ValueError("Validation rows only")
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate validation ID")
    db = (bulk / "pairs.sqlite3").resolve().as_uri() + "?mode=ro"
    with np.load(bulk / "geometry_masks.npz", allow_pickle=False) as src:
        zones = {name: content_zones(src[name]) for name in src.files}
    ids = []
    conn = sqlite3.connect(db, uri=True)
    try:
        for row in rows:
            found = conn.execute("SELECT mask_id FROM geometry WHERE sample_id=?", (row["sample_id"],)).fetchall()
            if len(found) != 1 or found[0][0] not in zones:
                raise ValueError(f"Missing or ambiguous geometry for {row['sample_id']}")
            ids.append(found[0][0])
    finally:
        conn.close()
    return ids, np.stack([zones[key] for key in ids])


def region_counts(target, prediction, confidence, zones):
    """Counts per image and zone. Exclude only unlabeled pixels."""
    if not (target.shape == prediction.shape == confidence.shape == zones.shape and target.ndim == 3):
        raise ValueError("Shape mismatch in geometry audit")
    if (not np.isin(target, [0, 1, 2, IGNORE_INDEX]).all() or not np.isin(zones, [0, 1, 2]).all()
            or not np.isin(prediction, [0, 1, 2]).all() or not np.isfinite(confidence).all()):
        raise ValueError("Invalid audit inputs")
    keep = target != IGNORE_INDEX
    key = (3 * np.arange(len(target))[:, None, None] + zones)[keep]
    truth, pred = target[keep], prediction[keep]
    wrong = (truth == 2) & (pred == 0) & (confidence[keep] >= 0.8)
    cm = np.bincount(9 * key + 3 * truth + pred, minlength=27 * len(target))
    errors = np.bincount(key[wrong], minlength=3 * len(target))
    return cm.reshape(-1, 3, 3, 3), errors.reshape(-1, 3)


def _summary(counts, errors):
    return {key: {"confusion_matrix": counts[i].tolist(), CONFIDENT: int(errors[i])}
            for i, key in enumerate(ZONES)}


def _reconcile(rows, report, counts, errors):
    indices = defaultdict(list)
    for i, row in enumerate(rows):
        indices[row["split_group"]].append(i)
    if set(indices) != set(report["by_episode"]):
        raise ValueError("Replay episode roster changed")
    changes = {}
    for name, members in indices.items():
        reference = report["by_episode"][name]
        matrix = counts[members].sum(axis=(0, 1))
        delta = matrix - np.asarray(reference["confusion_matrix"])
        gap = int(errors[members].sum()) - reference[CONFIDENT]
        if np.any(delta.sum(axis=1)):
            raise ValueError("Validation labels changed")
        if gap or np.any(delta):
            changes[name] = {"confusion_delta": delta.tolist(), "confident_delta": gap}
    return changes


@torch.inference_mode()
def audit(human, bulk, runs, device="cpu"):
    human = human.resolve()
    records = human / "records.jsonl"
    records_sha = sha256(records)
    rows = [row for line in records.read_text().splitlines() if (row := json.loads(line))["split"] == "validation"]
    ids, zones = map_geometry(rows, bulk)
    cases = [{"sample_id": r["sample_id"], "episode": r["split_group"], "adapter_era": r["camera_era"],
              "mask_id": key} for r, key in zip(rows, ids, strict=True)]
    masks_sha = sha256(bulk / "geometry_masks.npz")
    assignments = check_geometry(cases, masks_sha)
    images, target = load_validation(human, 128, rows)
    image = torch.from_numpy(np.ascontiguousarray(images)).to(device)
    results = {}
    for path in runs:
        quality = json.loads((path / "quality.json").read_text())
        run_hash = sha256(path / "run.json")
        if (quality["run_sha256"] != run_hash or quality["final_test_used"] is not False
                or quality["runtime_eligible"] is not False or quality["dataset"]["records_sha256"] != records_sha
                or quality["status"] != "research_validation_only"):
            raise ValueError(f"Unexpected run or validation population in {path}")
        name = f"{path.parent.name}/{path.name}"
        if name in results:
            raise ValueError("Duplicate run name")
        results[name] = {}
        for filename, key, digest in (("best", "validation", "checkpoint_sha256"),
                                      ("last", "last_validation", "last_checkpoint_sha256")):
            pt = path / (filename + ".pt")
            if sha256(pt) != quality[digest]:
                raise ValueError(f"Changed checkpoint {pt}")
            model, state = load_checkpoint(pt)
            if (state["run_sha256"] != run_hash or state["size"] != 128
                    or state["epoch"] != quality[filename + "_epoch"]):
                raise ValueError(f"Mismatched checkpoint metadata in {pt}")
            model.to(device)
            logits = torch.cat([model(x) for x in image.split(16)])
            if not torch.isfinite(logits).all():
                raise ValueError("Nonfinite logits")
            prediction = logits.argmax(1).cpu().numpy()
            confidence = logits.softmax(1).amax(1).cpu().numpy()
            counts, errors = region_counts(target, prediction, confidence, zones)
            report = quality[key]
            changes = _reconcile(rows, report, counts, errors)
            # A float64 reduction cross-checks the training loop's FP32 batch means.
            valid = target != IGNORE_INDEX
            x = logits.permute(0, 2, 3, 1).cpu().numpy()[valid].astype(np.float64)
            nll = np.logaddexp.reduce(x, axis=1) - x[np.arange(len(x)), target[valid]]
            image_loss = np.bincount(np.nonzero(valid)[0], weights=nll, minlength=len(rows))
            loss_delta = float(nll.mean() - report["unweighted_partial_cross_entropy"])
            results[name][filename] = {
                "sha256": quality[digest], "epoch": state["epoch"], "episode_disagreements": changes,
                "episode_counts_match": not changes, "nll_within_1e_6": abs(loss_delta) <= 1e-6,
                "nll": float(nll.mean()), "nll_delta": loss_delta,
                "overall": _summary(counts.sum(axis=0), errors.sum(axis=0)),
                "by_image": {r["sample_id"]: {"nll_sum": float(image_loss[i]), **_summary(counts[i], errors[i])}
                             for i, r in enumerate(rows)},
            }
    return {"split": "validation", "final_test_used": False, "records_sha256": records_sha,
            "content_masks_sha256": masks_sha, "assignments_sha256": assignments, "class_order": list(CLASS_NAMES),
            "orientation": "rows=truth, columns=prediction", "max_softmax_diagnostic_threshold": 0.8,
            "device": torch.cuda.get_device_name(0) if device == "cuda" else device, "torch": str(torch.__version__),
            "geometry": cases, "runs": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--human-root", type=Path, required=True)
    parser.add_argument("--bulk-root", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(audit(args.human_root, args.bulk_root, args.runs, args.device), allow_nan=False))
