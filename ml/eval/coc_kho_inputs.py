"""Recover the exact input pixels to the frozen KHOnet single-frame correction."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval import coc_external as ext, coc_kho as kho, coc_kho_score
from ml.train import coc_temporal as features

N = 13525
ROI = str(ext.PRIMARY)
MASK = torch.from_numpy(ext.APERTURES[ROI])
PIXELS = int(MASK.sum())


def reference(previous, seed, roster):
    path, receipt = coc_kho_score.verify(previous / str(seed), seed, len(roster))
    with path.open() as stream:
        rows = {r["id"]: r["apertures"][ROI] for r in map(json.loads, stream)}
    if rows.keys() != roster.keys():
        raise ValueError("Invalid IBR-123 population")
    return rows, receipt


def memmap(folder, name, width):
    return np.lib.format.open_memmap(folder / (name+".npy"), mode="w+", dtype="<f4",
                                     shape=(N, PIXELS, width))


@torch.inference_mode()
def run(archive, previous, legacy, out, seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model, _, identity = ext.load(legacy, seed)
    roster = kho.roster(archive)
    ref, receipt = reference(previous, seed, roster)
    if receipt["model"] != identity:
        raise ValueError("Unpaired weights")
    folder = out / str(seed)
    folder.mkdir(parents=True, exist_ok=False)
    logits = memmap(folder, "logits", 3)
    appearance = memmap(folder, "appearance", 6) if seed == min(ext.TRIALS) else None
    names = []
    start = monotonic()
    for name, image in kho.frames(archive / kho.ARCHIVE, roster):
        if roster[name]["class_in_tar"] not in {"ClearNoAurora", "CloudyNoAurora"}:
            continue
        i = len(names)
        rgb = image[None]
        z = model(rgb)
        scores = z[0, :, MASK].T.contiguous()
        chosen = scores.argmax(1)
        if (not torch.isfinite(scores).all() or int((chosen != 2).sum()) != ref[name]["visible"]
                or int((chosen == 1).sum()) != ref[name]["cloud"]["original"]):
            raise ValueError(f"Original IBR-123 counts changed for {name}")
        logits[i] = scores.numpy()
        if appearance is not None:
            # Same six present-image features for all seeds, independent of logits and history.
            luma, detail, texture = features._appearance(rgb)
            x = torch.cat((rgb, detail, texture, features._mean(luma, 9)), dim=1)
            appearance[i] = x[0, :, MASK].T.numpy()
        names.append(name)
        if i % 500 == 0:
            print(seed, i+1, round(monotonic()-start, 1), flush=True)
    if len(names) != N or len(set(names)) != N:
        raise ValueError("Incomplete primary cohort")
    logits.flush()
    if appearance is not None:
        appearance.flush()
    write_json(folder / "roster.json", names)
    files = [folder / "roster.json", *sorted(folder.glob("*.npy"))]
    write_json(folder / "receipt.json", dict(model=identity, archive=kho.TAR_SHA, index=kho.INDEX_SHA,
               counts=receipt["counts"], code=sha256_file(__file__),
               digests={p.name: sha256_file(p) for p in files}))
    print(seed, "complete", len(names), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "previous", "legacy", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True, choices=ext.TRIALS)
    run(**vars(parser.parse_args()))
