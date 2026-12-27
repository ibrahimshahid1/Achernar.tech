"""E8 inner models for nested, episode-disjoint cloud reporting experiments.

Leave two folds out. One supplies training examples for a risk score, the
other is its outer test. One fit serves both directions. The tiny RGB
schedule mirrors the source-pinned E8 runner, which accepts one fold only.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.utils.data import DataLoader

from ml.coc import CLASS_NAMES, CONTRACT_VERSION
from ml.coc.checkpoint import load_checkpoint
from ml.coc.data import HumanCloudDataset
from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_e8 as e8
from ml.models.cloud_classifier import CloudSegmenter
from ml.models.cloud_losses import masked_cross_entropy
from ml.train import coc_folds as folds
from ml.train import coc_residual as residual
from ml.train import coc_temporal as temporal

PAIRS = tuple(combinations(range(folds.FOLDS), 2))
HEADS = ("weighted_current", "weighted_temporal")


def inner_split(rows, plan, omitted):
    """Return the frozen training order with both complete folds removed."""
    if (
        not isinstance(omitted, tuple)
        or any(type(i) is not int for i in omitted)
        or omitted not in PAIRS
        or set(plan.values()) != set(range(folds.FOLDS))
    ):
        raise ValueError("Expected two different, ordered fold indices")
    assigned = {r["sample_id"]: plan[r["split_group"]] for r in rows}
    if len(assigned) != len(rows) or set(assigned.values()) != set(range(folds.FOLDS)):
        raise ValueError("Missing fold or repeated image")
    return dict(
        omitted=list(omitted),
        fit=[name for name, fold in assigned.items() if fold not in omitted],
        excluded=[[name for name, fold in assigned.items() if fold == i] for i in omitted],
    )


def context(human, source, database):
    rows, plan = folds.roster(human)
    if folds.fingerprint(plan) != e8.PLAN_SHA:
        raise ValueError("Unexpected development plan")
    # Only roster metadata for validation is needed to check predecessor ownership.
    data = HumanCloudDataset(human, "train", temporal.SIZE, training_ids=[x["sample_id"] for x in rows])
    val = HumanCloudDataset(human, "validation", temporal.SIZE)
    history = temporal.check_history(source, database, data, val, e8.MANIFEST_SHA)
    return rows, plan, history


def train_rgb(human, names, seed):
    torch.manual_seed(seed)
    data = folds.dataset(human, names, augment=True)
    data.cache = [data.base[i] for i in range(len(data))]
    counts = data.pixel_counts_by_image().sum(0)
    if (counts <= 0).any():
        raise ValueError("Missing training class")
    weights = 1.0 / np.sqrt(counts.astype(np.float64))
    weights = torch.tensor(weights / weights.mean(), dtype=torch.float32)
    loader = DataLoader(
        data, batch_size=folds.BATCH, shuffle=True, generator=torch.Generator().manual_seed(seed)
    )
    model = CloudSegmenter(variant="tiny").train()
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=folds.EPOCHS * len(loader))
    losses = []
    start = monotonic()
    for epoch in range(folds.EPOCHS):
        total = 0.0
        seen = []
        for batch in loader:
            seen.extend(batch["sample_id"])
            opt.zero_grad(set_to_none=True)
            loss = masked_cross_entropy(model(batch["image"]), batch["mask"], class_weights=weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            opt.step()
            lr.step()
            total += loss.item()
        if sorted(seen) != sorted(names):
            raise ValueError("Training roster drift")
        losses.append(total / len(loader))
        print(epoch + 1, losses[-1], round(monotonic() - start, 1), flush=True)
    if lr.get_last_lr() != [0.0]:
        raise ValueError("Cosine did not reach zero")
    return model.eval(), counts.tolist(), losses


def folder(runs, seed, omitted):
    return runs / "inner" / f"{seed}-{omitted[0]}-{omitted[1]}"


def provenance(split, seed):
    return dict(
        split=split,
        seed=seed,
        plan=e8.PLAN_SHA,
        manifest=e8.MANIFEST_SHA,
        sources={**e8.sources(), "nested": sha256_file(Path(__file__))},
        runtime_eligible=False,
        final_test_used=False,
    )


def train(human, source, database, runs, seed, omitted):
    if seed not in folds.SEEDS:
        raise ValueError("Unexpected seed")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    rows, plan, history = context(human, source, database)
    split = inner_split(rows, plan, omitted)
    names = split["fit"]
    receipt = provenance(split, seed)
    out = folder(runs, seed, omitted)
    out.mkdir(parents=True, exist_ok=False)
    print(seed, omitted, len(names), flush=True)
    model, counts, losses = train_rgb(human, names, seed)
    data = folds.dataset(human, names)
    chosen = residual.selection(names)
    bank = {}
    torch.set_num_threads(2)
    residual.collect(bank, chosen, temporal.batches(data, model, source, history))
    pixels, truth = residual.assemble(bank, chosen)
    del bank
    heads, curves = {}, {}
    for key in HEADS:
        head, curves[key] = residual.fit(pixels, truth, counts, seed, key.split("_")[1], "weighted")
        heads[key] = head.state_dict()
    if provenance(split, seed) != receipt:
        raise ValueError("Sources changed during fit")
    receipt.update(
        counts=counts,
        sample_counts=torch.bincount(truth).tolist(),
        losses=losses,
        curves=curves,
        torch=str(torch.__version__),
    )
    path = out / "model.pt"
    torch.save(
        dict(
            contract_version=CONTRACT_VERSION,
            class_order=list(CLASS_NAMES),
            variant="tiny",
            size=folds.SIZE,
            state_dict=model.state_dict(),
            heads=heads,
            nested=folds.fingerprint(receipt),
        ),
        path,
    )
    receipt["checkpoint"] = sha256_file(path)
    with (out / "run.json").open("x") as stream:
        json.dump(receipt, stream, allow_nan=False)
    print("verified", receipt["checkpoint"], flush=True)


def load(runs, seed, split):
    root = folder(runs, seed, split["omitted"])
    receipt = json.loads((root / "run.json").read_bytes())
    path = root / "model.pt"
    sha = receipt.pop("checkpoint")
    if (
        seed not in folds.SEEDS
        or sha != sha256_file(path)
        or any(receipt.get(k) != v for k, v in provenance(split, seed).items())
        or len(receipt["losses"]) != folds.EPOCHS
    ):
        raise ValueError("Invalid nested training receipt")
    model, state = load_checkpoint(path)
    if (
        state["nested"] != folds.fingerprint(receipt)
        or state["size"] != folds.SIZE
        or state["variant"] != "tiny"
        or set(state["heads"]) != set(HEADS)
    ):
        raise ValueError("Nested weights or metadata changed")
    heads = {}
    for key in HEADS:
        head = residual.Head(key.split("_")[1])
        head.load_state_dict(state["heads"][key])
        heads[key] = head.eval()
    return model, heads, sha


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("human", "source", "database", "runs"):
        cli.add_argument("--" + arg, type=Path, required=True)
    cli.add_argument("--seed", type=int, choices=folds.SEEDS, required=True)
    cli.add_argument("--pair", type=int, choices=range(len(PAIRS)), required=True)
    args = vars(cli.parse_args())
    pair = PAIRS[args.pop("pair")]
    train(**args, omitted=pair)
