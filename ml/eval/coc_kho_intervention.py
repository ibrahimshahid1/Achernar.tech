"""Intervene on the correction branch only. Keep original logits and visibility fixed."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval import coc_external as ext, coc_kho as kho, coc_kho_inputs as cache, coc_replay

HEADS = ("weighted_current", "equal_current", "weighted_scores", "equal_scores",
         "cross_weighted_current", "cross_equal_current")
# These are branch interventions, not transformed camera images or calibrated replacements.
GROUPS = {"logits": (0, 1, 2), "rgb": (3, 4, 5), "local_mean": (8,), "detail": (6,),
          "texture": (7,), "spatial": (6, 7), "luminance_chroma": (3, 4, 5, 8),
          "appearance": (3, 4, 5, 6, 7, 8)}
ARMS = ("original", *HEADS, *("neutral_"+key for key in GROUPS),
        "neutral_luminance", "neutral_chroma", "neutral_luminance_spatial", "neutral_chroma_spatial")
LUMA = (.299, .587, .114)


def load_heads(legacy, seed):
    _, _, identity = ext.load(legacy, seed)
    _, heads = coc_replay.load_controls(legacy / "ibr99" / "validation" / str(seed), seed, None,
                                       identity["base"], HEADS)
    if any(h.temporal or h.training for h in heads.values()):
        raise ValueError("Expected frozen single-frame controls")
    return heads, identity


def read_cache(folder, seed, identity, previous):
    receipt = json.loads((folder / "receipt.json").read_text())
    files = {"roster.json", "logits.npy"}
    if seed == min(ext.TRIALS):
        files.add("appearance.npy")
    if (receipt["model"] != identity or identity["seed"] != seed
            or receipt["archive"] != kho.TAR_SHA or receipt["index"] != kho.INDEX_SHA
            or receipt["code"] != sha256_file(cache.__file__)
            or receipt["counts"] != previous["counts"]
            or receipt["digests"] != {k: sha256_file(folder / k) for k in files}):
        raise ValueError("Input cache is unverified")
    return json.loads((folder / "roster.json").read_text())


def input_receipts(inputs, seed):
    return {str(k): sha256_file(inputs / str(k) / "receipt.json") for k in {seed, min(ext.TRIALS)}}


def neutralize(head, pixels):
    """Group contributions interact. Replace one normalized feature group at a time.

    RGB is split into gray intensity and residual color. Center intensity and
    the gray neighborhood average together, or preserve intensity while
    assigning training-mean color differences. Neither arm clips channels.
    """
    z = head.normalize(pixels)
    for key, indices in GROUPS.items():
        altered = z.clone()
        altered[:, indices] = 0
        yield "neutral_"+key, altered
    deviation = pixels[:, 3:6] - head.mean[3:6]
    gray = (deviation @ pixels.new_tensor(LUMA))[:, None]
    y = z.clone()
    y[:, 3:6] = (deviation-gray) / head.scale[3:6]
    y[:, 8] = 0
    yield "neutral_luminance", y
    c = z.clone()
    c[:, 3:6] = gray / head.scale[3:6]
    yield "neutral_chroma", c
    for name, values in (("luminance", y), ("chroma", c)):
        altered = values.clone()
        altered[:, 6:8] = 0
        yield f"neutral_{name}_spatial", altered


def evaluate(pixels, heads):
    """Return cloud counts on one fixed mask including all tie cases."""
    logits = pixels[:, :3]
    visible = logits.argmax(1) != 2
    if not visible.any() or not torch.isfinite(pixels).all():
        raise ValueError("Invalid primary input or empty visibility")

    def count(output):
        if not torch.isfinite(output).all():
            raise ValueError("Nonfinite correction")
        return int(((output[:, 1] > output[:, 0]) & visible).sum())

    result = {"original": count(logits)}
    for name in HEADS:
        result[name] = count(heads[name](pixels))
    h = heads["weighted_current"]
    for name, z in neutralize(h, pixels):
        # Even neutral_logits retains the UNet residual skip path.
        result[name] = count(logits + h.layers(z))
    return int(visible.sum()), result


def assembled(logits, appearance):
    # Absent history channels are always zeroed after normalization by the six heads.
    pixels = torch.zeros((len(logits), 21), dtype=torch.float32)
    pixels[:, :3] = torch.from_numpy(logits)
    pixels[:, 3:9] = torch.from_numpy(appearance)
    return pixels


@torch.inference_mode()
def run(archive, previous, legacy, inputs, out, seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    heads, identity = load_heads(legacy, seed)
    roster = kho.roster(archive)
    ref, old = cache.reference(previous, seed, roster)
    shared = inputs / str(min(ext.TRIALS))
    folder = inputs / str(seed)
    receipts = input_receipts(inputs, seed)
    names = read_cache(folder, seed, identity, old)
    if folder != shared:
        base = min(ext.TRIALS)
        _, base_id = load_heads(legacy, base)
        _, base_receipt = cache.reference(previous, base, roster)
        if read_cache(shared, base, base_id, base_receipt) != names:
            raise ValueError("Misaligned feature rows")
    if len(names) != cache.N or set(names) != {k for k, v in roster.items()
                                               if v["class_in_tar"].endswith("NoAurora")}:
        raise ValueError("Wrong external cohort")
    scores = np.load(folder / "logits.npy", mmap_mode="c")
    appearance = np.load(shared / "appearance.npy", mmap_mode="c")
    if (scores.shape != (cache.N, cache.PIXELS, 3) or appearance.shape != (cache.N, cache.PIXELS, 6)
            or scores.dtype != np.float32 or appearance.dtype != np.float32):
        raise ValueError("Invalid model cache dimensions")
    start = monotonic()
    output = out / str(seed)
    output.mkdir(parents=True, exist_ok=False)
    with (output / "probe.jsonl").open("x") as f:
        for i, name in enumerate(names):
            n, clouds = evaluate(assembled(scores[i], appearance[i]), heads)
            prior = ref[name]
            if (n, clouds["original"], clouds["weighted_current"]) != (
                    prior["visible"], prior["cloud"]["original"], prior["cloud"]["current"]):
                raise ValueError(f"Reference counts changed for {name}")
            f.write(json.dumps(dict(id=name, n=n, cloud=clouds), separators=(",", ":"))+"\n")
            if i % 500 == 0:
                print(seed, i+1, round(monotonic()-start, 1), flush=True)
    if input_receipts(inputs, seed) != receipts:
        raise ValueError("Inputs changed during the probe")
    write_json(output / "receipt.json", dict(model=identity, code=sha256_file(__file__), inputs=receipts,
               archive=kho.TAR_SHA, matched=len(names), source=old["counts"],
               counts=sha256_file(output / "probe.jsonl"), runtime_eligible=False))
    print(seed, "complete", len(names), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "previous", "legacy", "inputs", "out"):
        cli.add_argument("--"+key, type=Path, required=True)
    cli.add_argument("--seed", type=int, required=True, choices=ext.TRIALS)
    run(**vars(cli.parse_args()))
