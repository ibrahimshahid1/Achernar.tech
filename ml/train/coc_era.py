"""E9 development-only comparison across the public camera geometry change.

Every target belongs to an omitted episode from the original E8 plan.
Train on only one era at a time. Both arms see exactly as many images
as there are eligible later-era training images in the remaining folds.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import torch

from ml.coc import CLASS_NAMES, CONTRACT_VERSION
from ml.coc.checkpoint import load_checkpoint
from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_e8 as e8
from ml.train import coc_folds as folds
from ml.train import coc_nested as nested
from ml.train import coc_residual as residual
from ml.train import coc_temporal as temporal

ERAS = ("before_geometry_change", "after_geometry_change")
HEADS = tuple(f"{w}_{name}" for w in residual.WEIGHTS for name in ("current", "temporal"))


def subset(sizes, n, fold):
    """First exact subset of complete groups in a fixed, label-free order."""
    if n <= 0 or any(v <= 0 for v in sizes.values()):
        raise ValueError("Invalid episode size")
    reachable = {0: ()}
    for group in sorted(sizes, key=lambda g: folds.fingerprint(["E9", fold, g])):
        for total, path in list(reachable.items()):
            target = total + sizes[group]
            if target <= n:
                reachable.setdefault(target, path + (group,))
        if n in reachable:
            return set(reachable[n])
    raise ValueError("No exact match using complete episodes")


def partition(rows, plan, fold, era):
    if type(fold) is not int or fold not in range(folds.FOLDS) or era not in ERAS:
        raise ValueError("Invalid fold or era")
    sizes = {k: Counter() for k in ERAS}
    owners = {}
    ids = set()
    test = []
    for r in rows:
        g, k, name = r["split_group"], r["camera_era"], r["sample_id"]
        if (
            k not in ERAS
            or owners.setdefault(g, k) != k
            or name in ids
            or r["split"] != "train"
            or not r["training_eligible"]
            or g not in plan
        ):
            raise ValueError("Invalid development episodes")
        ids.add(name)
        if plan[g] == fold:
            test.append(name)
        else:
            sizes[k][g] += 1
    if owners.keys() != plan.keys() or set(plan.values()) != set(range(folds.FOLDS)):
        raise ValueError("Invalid episode plan")
    target = sum(sizes[ERAS[1]].values())
    groups = subset(sizes[era], target, fold)
    train = [r["sample_id"] for r in rows if r["split_group"] in groups]
    if len(train) != target or set(train).intersection(test) or not test:
        raise ValueError("Invalid matched training sets")
    return dict(era=era, fold=fold, fit=train, groups=sorted(groups), evaluation=test)


def inputs(split, seed):
    if type(seed) is not int or seed not in folds.SEEDS:
        raise ValueError("Unknown seed")
    return dict(**nested.provenance(split, seed), era_source=sha256_file(Path(__file__)))


def folder(runs, split, seed):
    return runs / f"{seed}-{split['fold']}-{ERAS.index(split['era'])}"


def save(path, body):
    with path.open("x") as stream:
        json.dump(body, stream, allow_nan=False, separators=(",", ":"))
        stream.write("\n")


def fit(human, source, history, split, seed, out):
    config = inputs(split, seed)
    names = split["fit"]
    out.mkdir(parents=True, exist_ok=False)
    model, counts, losses = nested.train_rgb(human, names, seed)
    torch.set_num_threads(2)
    data = folds.dataset(human, names)
    selected = residual.selection(names)
    bank = {}
    residual.collect(bank, selected, temporal.batches(data, model, source, history))
    x, truth = residual.assemble(bank, selected)
    del bank
    heads, curves = {}, {}
    for key in HEADS:
        weight, feature = key.split("_")
        head, curves[key] = residual.fit(x, truth, counts, seed, feature, weight)
        heads[key] = head.state_dict()
    if config != inputs(split, seed):
        raise ValueError("Training source changed")
    config.update(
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
            era_fingerprint=folds.fingerprint(config),
        ),
        path,
    )
    save(out / "fit.json", dict(config, checkpoint=sha256_file(path)))


def load(out, split, seed):
    record = json.loads((out / "fit.json").read_bytes())
    digest = record.pop("checkpoint")
    path = out / "model.pt"
    if (
        digest != sha256_file(path)
        or any(record.get(k) != v for k, v in inputs(split, seed).items())
        or len(record["losses"]) != folds.EPOCHS
        or set(record["curves"]) != set(HEADS)
    ):
        raise ValueError("Invalid training receipt")
    model, state = load_checkpoint(path)
    if (
        state["era_fingerprint"] != folds.fingerprint(record)
        or state["variant"] != "tiny"
        or state["size"] != folds.SIZE
        or set(state["heads"]) != set(HEADS)
    ):
        raise ValueError("Invalid era checkpoint")
    heads = {}
    for key in HEADS:
        head = residual.Head(key.split("_")[1])
        head.load_state_dict(state["heads"][key])
        heads[key] = head.eval()
    return model, heads, digest


def trial(human, source, database, runs, seed, fold, era, replay=False):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    rows, plan, history = nested.context(human, source, database)
    split = partition(rows, plan, fold, era)
    out = folder(runs, split, seed)
    print(seed, fold, era, len(split["fit"]), len(split["evaluation"]), flush=True)
    if not replay:
        fit(human, source, history, split, seed, out)
    model, heads, digest = load(out, split, seed)
    data = folds.dataset(human, split["evaluation"])
    frames = e8.evaluate(data, human, model, source, history, heads)
    result = dict(frames=frames, checkpoint=digest, training=sha256_file(out / "fit.json"))
    path = out / "scores.json"
    if not replay:
        save(path, result)
    elif json.loads(path.read_bytes()) != result:
        raise ValueError("Era replay mismatch")
    print("replayed" if replay else "trained", digest, sha256_file(path), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("human", "source", "database", "runs"):
        cli.add_argument("--" + arg, type=Path, required=True)
    cli.add_argument("--seed", type=int, choices=folds.SEEDS, required=True)
    cli.add_argument("--fold", type=int, choices=range(folds.FOLDS), required=True)
    cli.add_argument("--era", choices=ERAS, required=True)
    cli.add_argument("--replay", action="store_true")
    trial(**vars(cli.parse_args()))
