"""Post-hoc E7 diagnostic. Freeze obstruction decisions and vary only sky vs cloud."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from ml.coc import IGNORE_INDEX
from ml.coc.checkpoint import load_checkpoint
from ml.coc.data import HumanCloudDataset
from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_e5, coc_native, coc_temporal
from ml.eval.coc_history import MANIFEST_SHA
from ml.train import coc_temporal as detector


def route(original, secondary):
    """Take CHW logits at native resolution. Return hard labels, not probabilities."""
    if (original.shape != secondary.shape or original.ndim != 3 or original.shape[0] != 3
            or not torch.isfinite(original).all() or not torch.isfinite(secondary).all()):
        raise ValueError("Expected matching finite three-class logits")
    return torch.where(original.argmax(0) == 2, 2, secondary[:2].argmax(0))


def confusion(labels, mask):
    keep = mask != IGNORE_INDEX
    keys = 3 * mask[keep].astype(np.int64) + labels.numpy()[keep]
    return np.bincount(keys, minlength=9).reshape(3, 3)


@torch.no_grad()
def replay(human, controls, source, runs, seed):
    trial = runs / str(seed)
    report = json.loads((trial / "trial.json").read_text())
    history = json.loads((source / "manifest.json").read_text())
    checkpoint = controls / f"cosine-{seed}" / "last.pt"
    if (report["seed"] != seed or report["split"] != coc_e5.SPLIT_SHA or report["runtime_eligible"]
            or report["final_test_used"] or report["manifest"] != MANIFEST_SHA
            or sha256_file(source / "manifest.json") != MANIFEST_SHA
            or sha256_file(trial / "heads.pt") != report["heads"]
            or sha256_file(checkpoint) != report["checkpoint"]
            or sha256_file(Path(detector.__file__)) != report["train_sha256"]
            or sha256_file(Path(coc_temporal.__file__)) != report["eval_sha256"]):
        raise ValueError("E7 source or inputs changed")
    state = torch.load(trial / "heads.pt", map_location="cpu", weights_only=True)
    if state["base"] != report["checkpoint"] or state["manifest"] != MANIFEST_SHA or state["seed"] != seed:
        raise ValueError("Wrong head identity")
    heads = []
    for key in ("current", "temporal"):
        head = detector.ResidualHead(key == "temporal")
        head.load_state_dict(state["research_e7"][key])
        heads.append(head.eval())
    model, _ = load_checkpoint(checkpoint)
    inputs = coc_e5.Inputs.load(human)
    data = HumanCloudDataset(human, "validation", detector.SIZE)
    rows = []
    for batch, x, age, wrong in detector.batches(data, model, source, history, mirrored=True):
        logits = detector.predict(x, age, wrong, *heads)
        for i, name in enumerate(batch["sample_id"]):
            target, group, mask, _ = inputs.targets[len(rows)]
            reference = report["frames"][len(rows)]
            if name != target or name != reference["name"] or group != reference["group"]:
                raise ValueError("E7 validation target mismatch")
            matrices = {}
            for arm in ("original", "current", "temporal"):
                z = coc_native.project(logits[arm][i:i+1], (512, 512), "bilinear")[0]
                if arm == "original":
                    original = z
                raw = confusion(z.argmax(0), mask)
                if raw.ravel().tolist() != reference["counts"][arm][:9]:
                    raise ValueError("E7 classifications did not reproduce")
                routed = confusion(route(original, z), mask)
                if arm != "original" and not np.array_equal(routed[:, 2], matrices["original"][:, 2]):
                    raise ValueError("Obstruction column changed")
                matrices[arm] = routed
            rows.append(dict(name=name, group=group, confusion={k: v.tolist() for k, v in matrices.items()}))
    if len(rows) != 150:
        raise ValueError("Incomplete diagnostic")
    return rows


def compare(rows):
    """Paired episode bootstrap. This diagnostic has no new acceptance threshold."""
    groups = defaultdict(lambda: np.zeros((3, 3, 3), dtype=np.int64))
    for trial in rows:
        if [(r["name"], r["group"]) for r in trial] != [(r["name"], r["group"]) for r in rows[0]]:
            raise ValueError("Different validation examples")
        for r in trial:
            groups[r["group"]] += np.asarray([r["confusion"][k] for k in ("original", "current", "temporal")])
    counts = np.stack(list(groups.values()))
    n = len(groups)
    draws = np.random.default_rng(17).multinomial(n, np.full(n, 1/n), 10000)
    cloud = counts[:, :, 1, 1]
    union = counts[:, :, 1, :].sum(-1) + counts[:, :, :, 1].sum(-1) - cloud
    total = counts[:, :, 1, :].sum(-1)
    if not np.array_equal(counts[:, :, :, 2], np.repeat(counts[:, :1, :, 2], 3, axis=1)):
        raise ValueError("Unpaired obstruction decisions")
    summary = {}
    for metric, denom in (("cloud_iou", union), ("cloud_recall", total)):
        values = cloud.sum(0) / denom.sum(0)
        weighted = draws @ denom
        sample = np.divide(draws @ cloud, weighted, out=np.full(weighted.shape, np.nan), where=weighted > 0)
        summary[metric] = dict(original=values[0], current=values[1], temporal=values[2])
        for i, key in enumerate(("original", "current")):
            delta = sample[:, 2] - sample[:, i]
            summary[metric]["vs_"+key] = dict(delta=values[2]-values[i],
                                               paired_95=np.nanquantile(delta, [.025, .975]).tolist())
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("human", "controls", "source", "runs", "out"):
        cli.add_argument("--"+key, type=Path, required=True)
    args = cli.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    trials = [replay(args.human, args.controls, args.source, args.runs, seed) for seed in coc_e5.SEEDS]
    result = dict(post_hoc=True, runtime_eligible=False, seeds=list(coc_e5.SEEDS),
                  summary=compare(trials), trials=trials)
    with args.out.open("x") as stream:
        json.dump(result, stream, allow_nan=False, indent=2)
        stream.write("\n")
