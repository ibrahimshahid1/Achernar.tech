"""Identify what partial public labels can establish about camera coverage.

Use the same E8 obstruction logits throughout. Separate the effect of
annotation support from projecting 128x128 logits to the 512x512 grid.
This analysis is retrospective. It supplies no features to the screen.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ml.coc.checkpoint import load_checkpoint
from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_e8 as e8
from ml.eval import coc_e8_summary as summary
from ml.eval import coc_native
from ml.eval import coc_risk_inputs as inputs
from ml.train import coc_folds as folds
from ml.train import coc_nested as nested


def bounds(counts, support):
    """Sharp obstruction and marginal cloud bounds. Unknown pixels may take any label.

    Cloud extrema set every missing pixel to clear or cloudy respectively.
    Assigning them to obstruction cannot extend either bound. If every pixel
    is known blocked there is no possible visible-sky fraction.
    """
    if (
        len(counts) != 3
        or any(type(i) is not int or i < 0 for i in counts)
        or type(support) is not int
        or support <= 0
        or sum(counts) > support
    ):
        raise ValueError("Invalid producer support")
    clear, cloud, blocked = counts
    missing = support - sum(counts)
    open_max = support - blocked
    classification = (
        "high"
        if 10 * blocked > 3 * support
        else "low"
        if 10 * (blocked + missing) <= 3 * support
        else "ambiguous"
    )
    return dict(
        counts=counts,
        support=support,
        missing=missing,
        gate=classification,
        blocked_range=[blocked / support, (blocked + missing) / support],
        cloud_range=[cloud / open_max, (cloud + missing) / open_max] if open_max else None,
        possibly_no_sky=(clear + cloud) == 0,
    )


def area(keep, truth, native, active):
    """Aggregate original-grid predictions at three nested or intersected supports."""
    if (
        keep.dtype != torch.bool
        or native.dtype != torch.bool
        or active.dtype != torch.bool
        or not (keep.shape == native.shape == active.shape)
        or truth.shape != (int(keep.sum()),)
        or not np.isin(truth, [0, 1, 2]).all()
    ):
        raise ValueError("Unexpected geometry or labels")

    def fraction(mask):
        n = int(mask.sum())
        return int(native[mask].sum()) / n if n else None

    inside = active[keep].numpy()
    counts = np.bincount(truth[inside], minlength=3).tolist()
    return dict(
        partial=fraction(keep),
        intersection=fraction(keep & active),
        full=fraction(active),
        outside=int((~inside).sum()),
        **bounds(counts, int(active.sum())),
    )


def summarize(rows):
    def report(sub):
        supported = [r for r in sub if r["area"] is not None]
        a = [r["area"] for r in supported]
        table = Counter(item["gate"] for item in a)
        keys = ("partial", "intersection", "full", "model")
        transitions = {}
        for left, right in zip(keys, keys[1:]):
            eligible = [r for r in a if r[left] is not None and r[right] is not None]
            transitions[left + "_to_" + right] = dict(
                n=len(eligible),
                opened=sum(r[left] > 0.30 >= r[right] for r in eligible),
                closed=sum(r[right] > 0.30 >= r[left] for r in eligible),
            )
        span = [r["cloud_range"][1] - r["cloud_range"][0] for r in a if r["cloud_range"]]
        return dict(
            cases=len(sub),
            unknown=len(sub) - len(a),
            bounds=table,
            transitions=transitions,
            above={k: sum(r[k] is not None and r[k] > 0.30 for r in a) for k in keys},
            outside=sum(r["outside"] for r in a),
            median_annotation=float(np.median([1 - r["missing"] / r["support"] for r in a])) if a else None,
            median_cloud_span=float(np.median(span)) if span else None,
            confirmed_miss=sum(r["gate"] == "high" and r["model"] <= 0.30 for r in a),
            confirmed_false=sum(r["gate"] == "low" and r["model"] > 0.30 for r in a),
        )

    return dict(all=report(rows), high_on_partial=report([r for r in rows if r["high_on_partial"]]))


@torch.no_grad()
def evaluate(human, source, database, runs, controls, seed):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    roster, plan, history = nested.context(human, source, database)
    assignments, masks = inputs.geometry(database, history)
    reference = inputs.single_run(runs, seed, None)
    data = json.loads(reference.read_bytes())
    if (
        data["versions"] != inputs.versions()
        or data["geometry"] != folds.fingerprint(assignments)
        or data["seed"] != seed
        or data["pair"] is not None
        or data["runtime_eligible"] is not False
        or data["final_test_used"] is not False
        or data["masks"] != inputs.area.MASKS_SHA
        or data["plan"] != folds.fingerprint(plan)
        or data["manifest"] != e8.MANIFEST_SHA
        or [g["fold"] for g in data["groups"]] != [*range(folds.FOLDS), None]
    ):
        raise ValueError("Wrong development controls")
    records = {"cv": [], "validation": []}
    for group in data["groups"]:
        f = group["fold"]
        if f is None:
            path = controls / f"cosine-{seed}" / "last.pt"
            digest = sha256_file(path)
            if digest != summary.E4_COSINE[seed]:
                raise ValueError("Unexpected validation weights")
            model, _ = load_checkpoint(path)
            targets = e8.validate_assets(human)
            out = records["validation"]
        else:
            split = folds.partition(human, f)
            model, _, digest = e8.fold_model(runs, split, seed)
            targets = folds.dataset(human, split["evaluation"])
            out = records["cv"]
        if digest != group["checkpoint"] or len(targets) != len(group["frames"]):
            raise ValueError("Unexpected fold or predictions")
        j = 0
        for batch in DataLoader(targets, batch_size=folds.BATCH, shuffle=False):
            logits = model(batch["image"])
            projected = coc_native.project(logits, (512, 512), "bilinear")
            blocked = projected.argmax(1) == 2
            for i, name in enumerate(batch["sample_id"]):
                ref = group["frames"][j]
                row = targets.records[j]
                j += 1
                key = assignments[name]
                if name != ref["name"] or name != row["sample_id"] or ref["mask"] != key:
                    raise ValueError("Misaligned producer mask")
                keep, truth = e8.native_truth(human, row)
                scores = projected[i].permute(1, 2, 0)[keep]
                if e8.classify(scores, truth)[0] != ref["counts"]["original"]:
                    raise ValueError("Native prediction changed")
                result = None
                if key is not None:
                    small = masks[key]
                    n = int(small.sum())
                    b = int((logits[i].argmax(0)[small] == 2).sum())
                    if (n, b) != (ref["camera"]["support"], ref["camera"]["blocked"]):
                        raise ValueError("Producer-grid prediction changed")
                    full = small.repeat_interleave(4, 0).repeat_interleave(4, 1)
                    result = dict(area(keep, truth, blocked[i], full), model=b / n)
                out.append(
                    dict(
                        name=name,
                        group=row["split_group"],
                        area=result,
                        high_on_partial=bool(10 * (truth == 2).sum() > 3 * len(truth)),
                    )
                )
        print(seed, f, len(out), flush=True)
    if len(records["cv"]) != len(roster) or len(records["validation"]) != 150:
        raise ValueError("Incomplete coverage diagnostic")
    receipt = dict(
        runtime_eligible=False,
        final_test_used=False,
        seed=seed,
        source=sha256_file(Path(__file__)),
        original=sha256_file(reference),
        frames=records,
        summary={k: summarize(v) for k, v in records.items()},
    )
    with (runs / f"area-{seed}.json").open("x") as stream:
        json.dump(receipt, stream, allow_nan=False, separators=(",", ":"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("human", "source", "database", "runs", "controls"):
        cli.add_argument("--" + arg, type=Path, required=True)
    cli.add_argument("--seed", type=int, choices=folds.SEEDS, required=True)
    evaluate(**vars(cli.parse_args()))
