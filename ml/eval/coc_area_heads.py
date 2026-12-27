"""Compare frozen obstruction rules where the whole camera decision is identifiable.

These are post-hoc diagnoses. Use a single hard 30% cutoff at the original
producer grid. Never infer a label from a prediction on unannotated pixels.
"""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import torch

from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_area_bounds as bounds
from ml.eval import coc_replay as replay
from ml.eval import coc_risk_inputs as inputs
from ml.eval import coc_weights as weights
from ml.train import coc_folds as folds
from ml.train import coc_temporal as temporal


def camera_area(logits, content, observed):
    """Split the hard area by annotation availability without resampling labels.

    Each producer pixel covers exactly 4 x 4 native pixels. Count the labelled
    subpixels instead of discarding partially annotated generator cells.
    """
    if (
        logits.shape != (3, *content.shape)
        or content.ndim != 2
        or observed.shape != tuple(4 * n for n in content.shape)
        or content.dtype != torch.bool
        or observed.dtype != torch.bool
        or not content.any()
        or not torch.isfinite(logits).all()
    ):
        raise ValueError("Invalid obstruction map or geometry")
    hard = (logits.argmax(0) == 2) & content
    n = int(content.sum())
    blocked = int(hard.sum())
    known = observed.reshape(content.shape[0], 4, content.shape[1], 4).sum((1, 3))
    return dict(
        support=n,
        blocked=blocked,
        declines=10 * blocked > 3 * n,
        soft=float(logits[:, content].softmax(0)[2].mean()),
        labelled=int(known[content].sum()),
        labelled_blocked=int(known[hard].sum()),
    )


def variants(scores, i, age, offset):
    maps = {k: v[i] for k, v in scores.items()}
    active = 0 < age <= temporal.MAX_AGE
    if not active and any(not torch.equal(t, maps["original"]) for t in maps.values()):
        raise ValueError("Inactive correction changed logits")
    maps["remove_temporal"] = maps["weighted_temporal"] - offset[:, None, None] if active else maps["original"]
    return maps


@torch.no_grad()
def compare(data, human, source, history, model, folder, seed, fold, checkpoint, *, database, reference):
    report, heads = replay.load_controls(folder, seed, fold, checkpoint, weights.REFERENCE[1:])
    offset = weights.log_class_weights(report["fit_counts"])
    assignments, masks = inputs.geometry(database, history)
    frames = []
    for _, x, ages, entries in replay.native_batches(data, human, source, history, model, report["frames"]):
        scores = replay.control_scores(x, ages, heads)
        for i, (_, row, keep, truth) in enumerate(entries):
            name = row["name"]
            ref = reference[name]
            a = ref["area"]
            key = assignments[name]
            if (key is None) != (a is None) or row["group"] != ref["group"]:
                raise ValueError("Inconsistent camera reference")
            for k, v in scores.items():
                replay.checked_counts(replay.native_scores(v, i, keep), truth, row["counts"][k])
            estimates = {}
            if key is not None:
                for arm, value in variants(scores, i, int(ages[i]), offset).items():
                    out = camera_area(value, masks[key], keep)
                    if (
                        out["support"] * 16 != a["support"]
                        or out["labelled"] != sum(a["counts"])
                        or (arm == "original" and out["blocked"] / out["support"] != a["model"])
                    ):
                        raise ValueError("Camera geometry or prediction changed")
                    estimates[arm] = out
                inside = masks[key].repeat_interleave(4, 0).repeat_interleave(4, 1)[keep]
                counts = torch.bincount(torch.as_tensor(truth, dtype=torch.long)[inside], minlength=3).tolist()
                actual = bounds.bounds(counts, a["support"])
                if any(a[k] != v for k, v in actual.items()):
                    raise ValueError("Obstruction bounds changed")
            frames.append(
                dict(
                    name=name,
                    group=row["group"],
                    age=row["age"],
                    gate=a["gate"] if a else "missing",
                    estimates=estimates,
                )
            )
    return frames


def evaluate(human, source, database, runs, controls, seed):
    path = runs / f"area-{seed}.json"
    raw = json.loads(path.read_bytes())
    if (
        raw["source"] != sha256_file(Path(bounds.__file__))
        or raw["seed"] != seed
        or raw["original"] != sha256_file(inputs.single_run(runs, seed, None))
        or raw["runtime_eligible"] is not False
        or raw["final_test_used"] is not False
    ):
        raise ValueError("Wrong obstruction reference")
    reference = {q["name"]: q for split in ("cv", "validation") for q in raw["frames"][split]}
    if len(reference) != 795:
        raise ValueError("Wrong development roster")
    replay.run_trial(
        human,
        source,
        database,
        controls,
        runs,
        seed,
        name="area-heads",
        study_file=__file__,
        replay=partial(compare, database=database, reference=reference),
        dependencies=[("bounds", path), ("weights", weights.__file__), ("inputs", inputs.__file__)],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("human", "source", "database", "runs", "controls"):
        cli.add_argument("--" + arg, type=Path, required=True)
    cli.add_argument("--seed", type=int, choices=folds.SEEDS, required=True)
    evaluate(**vars(cli.parse_args()))
