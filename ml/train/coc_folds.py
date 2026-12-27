"""E8 development-only cross-fitting of the public cosine RGB baseline.

All 645 eligible E4 fitting images appear exactly once out of fold. No
calibration, validation or final labels are used to train or select a fold.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from ml.coc import CLASS_NAMES, CONTRACT_VERSION
from ml.coc.calibration_split import calibration_split
from ml.coc.data import HumanCloudDataset, asset
from ml.data_pipeline.public_common import sha256_file
from ml.eval.coc_e5 import SEEDS, SPLIT_SHA
from ml.models.cloud_classifier import CloudSegmenter
from ml.models.cloud_losses import masked_cross_entropy


FOLDS = 5
SIZE = 128
EPOCHS = 12
BATCH = 16


def fingerprint(data):
    return hashlib.sha256((json.dumps(data, indent=2, sort_keys=True)+"\n").encode()).hexdigest()


def assign(rows):
    """Stratify whole episodes by camera era and any native contamination."""
    by_group = defaultdict(list)
    for row in rows:
        if row["split"] != "train" or not row["training_eligible"]:
            raise ValueError("Only eligible development fitting rows may enter a fold")
        by_group[row["split_group"]].append(row)
    strata = defaultdict(list)
    for group, items in by_group.items():
        eras = {item["camera_era"] for item in items}
        if len(eras) != 1:
            raise ValueError("An episode cannot span camera eras")
        strata[eras.pop(), any(r["pixel_counts"]["2"] > 0 for r in items)].append(group)

    # Largest episodes first, break ties deterministically. Distribute by
    # stratum image count, then total images. No predictions enter the split.
    plan = {}
    totals = [0] * FOLDS
    for _, groups in sorted(strata.items()):
        local = [0] * FOLDS
        for group in sorted(groups, key=lambda g: (-len(by_group[g]), fingerprint(g))):
            fold = min(range(FOLDS), key=lambda i: (local[i], totals[i], i))
            plan[group] = fold
            local[fold] += len(by_group[group])
            totals[fold] += len(by_group[group])
    seen = {}
    for row in rows:
        group = row["split_group"]
        for key in ("rgb_sha256", "ancestor", "sample_id", "date"):
            value = row["sample_id"][:10] if key == "date" else row[key]
            if seen.setdefault((key, value), group) != group:
                raise ValueError(f"Shared {key} across episodes")
    return plan


def roster(human):
    split = calibration_split(human)
    if fingerprint(split) != SPLIT_SHA:
        raise ValueError("Expected the frozen E4 split")
    allowed = set(split["samples"]["fit"])
    rows = [row for row in map(json.loads, (human / "records.jsonl").read_text().splitlines())
            if row["sample_id"] in allowed]
    plan = assign(rows)
    if (len(rows) != 645 or len(allowed) != len(rows) or len(plan) != 137
            or set(plan) != set(split["episodes"]["fit"]) or set(plan.values()) != set(range(FOLDS))):
        raise ValueError("Incomplete fitting roster")
    return rows, plan


def partition(human, fold):
    if type(fold) is not int or fold not in range(FOLDS):
        raise ValueError("Invalid E8 fold")
    rows, plan = roster(human)
    fit, evaluation = [], []
    for row in rows:
        target = evaluation if plan[row["split_group"]] == fold else fit
        target.append(row["sample_id"])
    return dict(fold=fold, fit=fit, evaluation=evaluation, plan=plan, split=SPLIT_SHA)


def dataset(human, names, *, augment=False):
    data = HumanCloudDataset(human, "train", SIZE, training_ids=names, augment=augment)
    if [r["sample_id"] for r in data.records] != names:
        raise ValueError("Development fold order changed")
    for row in data.records:
        for kind in ("image", "mask"):
            if sha256_file(asset(human, row[kind])) != row[kind+"_sha256"]:
                raise ValueError("Development image or mask changed")
    return data


def train(human, fold, seed, out):
    if seed not in SEEDS:
        raise ValueError("Unexpected E8 seed")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    partitioned = partition(human, fold)
    data = dataset(human, partitioned["fit"], augment=True)
    # The only cached assets belong to the four training folds.
    data.cache = [data.base[i] for i in range(len(data))]
    counts = data.pixel_counts_by_image().sum(0)
    if (counts <= 0).any():
        raise ValueError("Class missing from training data")
    weights = 1 / np.sqrt(counts.astype(np.float64))
    weights = torch.tensor(weights / weights.mean(), dtype=torch.float32)
    loader = DataLoader(data, batch_size=BATCH, shuffle=True, generator=torch.Generator().manual_seed(seed))
    model = CloudSegmenter(variant="tiny").train()
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS*len(loader))
    out.mkdir(parents=True, exist_ok=False)
    losses = []
    start = time.monotonic()
    for epoch in range(EPOCHS):
        total = 0.
        seen = []
        for batch in loader:
            seen.extend(batch["sample_id"])
            opt.zero_grad(set_to_none=True)
            logits = model(batch["image"])
            loss = masked_cross_entropy(logits, batch["mask"], class_weights=weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            schedule.step()
            total += loss.item()
        if sorted(seen) != sorted(partitioned["fit"]):
            raise ValueError("Training draw differs from partition")
        losses.append(total / len(loader))
        print(f"Fold {fold} seed {seed} epoch {epoch+1} loss {losses[-1]:.5f} "
              f"elapsed {time.monotonic()-start:.1f} s", flush=True)
    if schedule.get_last_lr() != [0.]:
        raise ValueError("Unexpected final learning rate")
    record = dict(seed=seed, split=partitioned, training_counts=counts.tolist(), history=losses,
                  runtime_eligible=False, final_test_used=False, torch=str(torch.__version__),
                  source_sha256=sha256_file(Path(__file__)), updates=EPOCHS*len(loader))
    torch.save(dict(contract_version=CONTRACT_VERSION, class_order=list(CLASS_NAMES),
                    variant="tiny", size=SIZE, state_dict=model.state_dict(),
                    research_e8=fingerprint(record)), out/"last.pt")
    record["checkpoint"] = sha256_file(out/"last.pt")
    (out/"run.json").write_text(json.dumps(record, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--human", type=Path, required=True)
    parser.add_argument("--fold", type=int, choices=range(FOLDS), required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    train(**vars(parser.parse_args()))
