"""Reproduce the E5 intersection on fit and validation, with per-image votes.

The compressed output holds predictions only on native contamination labels.
Its rows follow the frozen adapter, then row-major positions within each mask.
Run on the training host. An episode mismatch invalidates the entire replay.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from ml.coc import CLASS_NAMES, IGNORE_INDEX
from ml.coc.calibration_split import calibration_split
from ml.coc.checkpoint import load_checkpoint
from ml.coc.data import HumanCloudDataset, asset, inspect_human_dataset
from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_e5 as e5, coc_native as native

ROLES = ("validation", "fit")
ARMS = ("cosine", "tiny192", "small128", "tiny224")
TRIALS = tuple(f"{arm}-{seed}" for arm in ARMS for seed in e5.SEEDS)
# Published E5 receipts, including final checkpoints, ordering and label support.
RECEIPTS = {
    "assessment": "9e7dcaa4d6cb4f40ba69a707fabc26099535f08e41056f1af909caabe116fc61",
    "fit": "adf2b20dbaf9944d52d6d8c26b287855ba8d01a600959000dfc24f331fc236f8",
    "overlap": "234539274662c98cfd7d3b8d233e07ff4aa17ca710d412409165115cee9b57fe",
}


def roster(human, role):
    """Check the split before opening any pixels. Never select calibration or test."""
    if role not in ROLES:
        raise ValueError("Expected fit or validation")
    human = Path(human)
    if sha256_file(human / "records.jsonl") != e5.RECORDS:
        raise ValueError("Unknown adapter index")
    split = calibration_split(human)
    if hashlib.sha256((json.dumps(split, sort_keys=True, indent=2) + "\n").encode()).hexdigest() != e5.SPLIT_SHA:
        raise ValueError("Unexpected E5 partition")
    kwargs = ({"split": "train", "training_ids": split["samples"]["fit"]} if role == "fit"
              else {"split": "validation"})
    rows = HumanCloudDataset(human, **kwargs).records
    groups = {row["split_group"] for row in rows}
    if (len(rows), len(groups)) != {"fit": (645, 137), "validation": (150, 28)}[role]:
        raise ValueError("Inconsistent sample or episode roster")
    if groups.intersection(split["episodes"]["calibration"]):
        raise ValueError("Calibration episode selected")
    return split, kwargs, rows


def targets_for(human, role):
    split, kwargs, rows = roster(human, role)
    # Match E5 provenance checks (train/validation byte hashes). Only the
    # selected records below enter image decoding and prediction.
    identity = inspect_human_dataset(human, verify_splits={"train", "validation"})
    targets, episodes = [], {}
    for row in rows:
        with Image.open(asset(human, row["mask"])) as f:
            mask = np.asarray(f)
        if mask.shape != (512, 512) or not np.isin(mask, [0, 1, 2, IGNORE_INDEX]).all():
            raise ValueError("Invalid label grid")
        group = row["split_group"]
        if episodes.setdefault(group, row["camera_era"]) != row["camera_era"]:
            raise ValueError("Changed camera era within episode")
        targets.append((row["sample_id"], group, mask, native.interior(mask)))
    return e5.Inputs(human, split, identity, targets, dict(sorted(episodes.items()))), kwargs


@torch.inference_mode()
def predict(model, data, inputs, expected):
    totals = {group: np.zeros(native.FIELDS) for group in inputs.episodes}
    votes = []
    for pos, batch in enumerate(DataLoader(data, batch_size=16, shuffle=False)):
        logits = native.project(model(batch["image"]), (512, 512), "bilinear")
        targets = inputs.targets[16 * pos:16 * pos + len(logits)]
        for i, (sample, group, mask, interior) in enumerate(targets):
            if (sample, group) != (batch["sample_id"][i], batch["split_group"][i]):
                raise ValueError("Mismatched sample order")
            totals[group] += native.image_counts(logits[i], mask, interior)
            scores = logits[i].permute(1, 2, 0)[torch.from_numpy(mask != IGNORE_INDEX)]
            pred = scores.log_softmax(dim=1).argmax(1).numpy()
            votes.append(pred[mask[mask != IGNORE_INDEX] == native.CONTAMINATION].astype(np.uint8))
        del logits
    if not np.allclose(np.array(list(totals.values())), expected, rtol=0, atol=1e-6):
        raise ValueError("Native episode scores differ from E5")
    return np.concatenate(votes)


def replay(human, e4, e5_root, out, role):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    reports = {}
    for key, digest in RECEIPTS.items():
        path = e5_root / (key + ".json")
        if sha256_file(path) != digest:
            raise ValueError(f"E5 receipt changed: {key}")
        reports[key] = json.loads(path.read_text())
    inputs, kwargs = targets_for(human, role)
    samples = [t[0] for t in inputs.targets]
    sizes = [int(np.count_nonzero(t[2] == native.CONTAMINATION)) for t in inputs.targets]
    votes, hashes = [], {}
    for arm in ARMS:
        data = HumanCloudDataset(human, size=e5.ARMS[arm][1], cache=True, **kwargs)
        for seed in e5.SEEDS:
            name = f"{arm}-{seed}"
            folder = (e4 if arm == "cosine" else e5_root) / name
            _, receipt = e5.verify(inputs, folder, arm, seed)
            trial = reports["assessment"]["trials"][name]
            fit = reports["fit"]["trials"][name]
            last = receipt["checkpoints"]["last"]
            if last != trial["artifact"]["checkpoints"]["last"] or last != fit["checkpoint"]:
                raise ValueError("Checkpoint changed")
            hashes[name] = last["sha256"]
            groups = reports["fit"]["episodes"] if role == "fit" else trial["episodes"]
            if list(inputs.episodes) != list(groups):
                raise ValueError("Episode order changed")
            model, _ = load_checkpoint(folder / "last.pt")
            expected = fit["rows"] if role == "fit" else trial["scores"]["last"]
            votes.append(predict(model, data, inputs, expected))
            print(role, name, len(votes[-1]), flush=True)
        del data
    values = np.stack(votes)
    if role == "validation":
        missed = (values != native.CONTAMINATION).all(0)
        counts = dict.fromkeys(inputs.episodes, 0)
        start = 0
        for (_, group, _, _), n in zip(inputs.targets, sizes, strict=True):
            counts[group] += int(missed[start:start+n].sum())
            start += n
        if counts != {k: v["missed_all_12"] for k, v in reports["overlap"]["by_episode"].items()}:
            raise ValueError("Shared misses disagree with E5")
    meta = dict(role=role, trials=hashes, classes=CLASS_NAMES, split=e5.SPLIT_SHA, receipts=RECEIPTS,
                replay_sha256=sha256_file(Path(__file__)), samples=samples, counts=sizes)
    with out.open("xb") as f:
        np.savez_compressed(f, metadata=json.dumps(meta), votes=values)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--human-root", type=Path, required=True)
    cli.add_argument("--e4-root", type=Path, required=True)
    cli.add_argument("--e5-root", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--role", choices=ROLES, required=True)
    args = cli.parse_args()
    replay(args.human_root, args.e4_root, args.e5_root, args.out, args.role)
