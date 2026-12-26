"""Frozen E6 research trial. Visibility here means the sky state is labelable.

The two alternatives share the same features, three raw channels and per-pixel
weights. The factorized output is intentionally incompatible with the deployed
three-logit checkpoint format. No hidden sky state is imputed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ml.coc.checkpoint import load_checkpoint
from ml.coc.data import HumanCloudDataset
from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_e5 as e5
from ml.models.cloud_classifier import CloudSegmenter
from ml.models.cloud_losses import masked_cross_entropy
from ml.train.train_cloud_segmentation import constant_baseline


def joint_log_probs(raw):
    """First two channels model sky/cloud given visibility, third models obstruction."""
    if raw.ndim != 4 or raw.shape[1] != 3:
        raise ValueError("Expected BCHW with three channels")
    obstruction = raw[:, 2:]
    state = F.log_softmax(raw[:, :2], dim=1)
    return torch.cat((F.logsigmoid(-obstruction) + state, F.logsigmoid(obstruction)), dim=1)


def model_hash(model):
    digest = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def train(human, controls, out, seed, arm):
    """Follow the tiny128 cosine control's draw order and final-epoch budget."""
    if seed not in e5.SEEDS or arm not in ("joint", "factorized"):
        raise ValueError("Unsupported trial")
    inputs = e5.Inputs.load(human)
    control = controls / f"cosine-{seed}"
    _, receipt = e5.verify(inputs, control, "cosine", seed)
    out.mkdir(parents=True, exist_ok=False)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    data = HumanCloudDataset(human, "train", 128, augment=True, cache=True,
                             training_ids=inputs.split["samples"]["fit"])
    counts = data.pixel_counts_by_image().sum(0)
    if len(data) != 645 or counts.tolist() != e5.FIT_PIXELS[128]:
        raise ValueError("Unexpected fitting support")
    weights = 1 / np.sqrt(counts.astype(np.float64))
    weights = torch.tensor(weights / weights.mean(), dtype=torch.float32)
    loader = DataLoader(data, batch_size=16, shuffle=True, generator=torch.Generator().manual_seed(seed))
    val = DataLoader(HumanCloudDataset(human, "validation", 128, cache=True), batch_size=16)
    model = CloudSegmenter(variant="tiny")
    initial = model_hash(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=12 * len(loader))
    # The baseline pass and each validation iterator draw one CPU loader seed.
    # Skipping these would silently change the next epoch's D4 rotations.
    constant_baseline(val, counts)
    history = []
    for epoch in range(1, 13):
        model.train()
        total = 0.
        draws = hashlib.sha256()
        for batch in loader:
            draws.update(batch["image"].numpy().tobytes())
            draws.update(batch["mask"].numpy().tobytes())
            optimizer.zero_grad(set_to_none=True)
            raw = model(batch["image"])
            scores = joint_log_probs(raw) if arm == "factorized" else raw
            loss = masked_cross_entropy(scores, batch["mask"], class_weights=weights)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            total += loss.item()
        model.eval()
        with torch.no_grad():
            correct = valid = 0
            for batch in val:
                raw = model(batch["image"])
                scores = joint_log_probs(raw) if arm == "factorized" else raw
                mask = batch["mask"]
                valid += int((mask != 255).sum())
                correct += int((scores.argmax(1) == mask).sum())
        row = dict(epoch=epoch, weighted_ce=total/len(loader), validation_accuracy=correct/valid,
                   draws_sha256=draws.hexdigest(), next_rate=schedule.get_last_lr()[0])
        history.append(row)
        print(json.dumps(row), flush=True)
    if arm == "joint" and model_hash(model) != model_hash(load_checkpoint(control / "last.pt")[0]):
        raise ValueError("Control did not reproduce archived parameters")
    # A distinct key and missing production contract prevent accidental use
    # of a conditional output by the ordinary segmentation loader.
    file = out / "research.pt"
    torch.save({"research_e6": model.state_dict(), "arm": arm, "seed": seed}, file)
    result = dict(arm=arm, seed=seed, history=history, split=e5.SPLIT_SHA, fit_pixels=counts.tolist(),
                  control=receipt["checkpoints"]["last"]["sha256"], runtime_eligible=False,
                  final_test_used=False, trainer_sha256=sha256_file(Path(__file__)),
                  initial=initial, final=model_hash(model), artifact=sha256_file(file))
    (out / "trial.json").write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("human", "controls", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=e5.SEEDS, required=True)
    parser.add_argument("--arm", choices=("joint", "factorized"), required=True)
    train(**vars(parser.parse_args()))
