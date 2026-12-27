"""Record E8 camera summaries and independent native targets for selective reporting.

A row with no geometry can never produce a report. The risk predictors see
publisher content masks and model-grid tensors only. Scoring uses the native targets only after computing those predictors.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import torch

from ml.coc.checkpoint import load_checkpoint
from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_e8 as e8
from ml.eval import coc_e8_summary as summary
from ml.eval import coc_prevalence as area
from ml.eval import coc_replay as replay
from ml.train import coc_folds as folds
from ml.train import coc_nested as nested
from ml.train import coc_temporal as temporal

BASE = "original"
CURRENT, TEMPORAL = nested.HEADS
REFERENCES = (BASE, "routed_" + CURRENT, "routed_" + TEMPORAL)
NAMES = (
    "blocked_fraction",
    "blocked_soft",
    "blocked_p90",
    "temporal_blocked",
    "visible_uncertainty",
    "sky_disagreement",
    "fraction_difference",
    "cloud_fraction",
    "brightness",
    "texture",
    "change",
    "correlation",
)


def camera(x, current, past, content):
    """Compute the camera predictors before applying a native annotation mask.

    'past' includes the temporal correction at the *current* exposure.
    Both visible fractions exclude exactly the original argmax obstructions.
    """
    size = temporal.SIZE
    if (
        x.shape != (temporal.CHANNELS, size, size)
        or content.dtype != torch.bool
        or content.shape != (size, size)
        or not content.any()
        or current.shape != (3, size, size)
        or past.shape != current.shape
        or not all(torch.isfinite(z).all() for z in (x, current, past))
    ):
        raise ValueError("Invalid camera support or features")
    original = x[:3, content]
    c = current[:, content]
    t = past[:, content]
    blocked = original.argmax(0) == 2
    support = int(blocked.numel())
    n = int(blocked.sum())
    result = dict(support=support, blocked=n, cloud=None, features=None)
    if n == support:
        return result
    soft = original.softmax(0)[2]
    visible = ~blocked
    estimate = t[:2, visible]
    sky = estimate.argmax(0)
    now = c[:2, visible].argmax(0)
    cloud = int(sky.sum())
    uncertainty = 1.0 - (estimate[1] - estimate[0]).mul(0.5).tanh().abs()
    # Channels are fixed by temporal.features. Use the same pooling supports
    # for a missing predecessor, whose placeholder is the current image.
    features = dict(
        blocked_fraction=n / support,
        blocked_soft=soft.mean(),
        blocked_p90=torch.quantile(soft, 0.90),
        temporal_blocked=t.softmax(0)[2].mean(),
        visible_uncertainty=uncertainty.mean(),
        sky_disagreement=(sky != now).float().mean(),
        fraction_difference=abs(cloud - int(now.sum())) / (support - n),
        cloud_fraction=cloud / (support - n),
        brightness=x[8, content].mean(),
        texture=x[7, content].mean(),
        change=x[temporal.CURRENT + 7, content].mean(),
        correlation=x[temporal.CURRENT + 10, content].mean(),
    )
    if tuple(features) != NAMES:
        raise ValueError("Unknown camera inputs")
    return dict(result, cloud=cloud, features={k: float(v) for k, v in features.items()})


def geometry(database, history):
    masks = area.load_masks(database.parent / "geometry_masks.npz")
    uri = database.resolve(strict=True).as_uri() + "?mode=ro&immutable=1"
    assignments = {}
    with closing(sqlite3.connect(uri, uri=True)) as conn:
        for name, record in history.items():
            found = conn.execute("SELECT mask_id FROM geometry WHERE sample_id=?", (name,)).fetchall()
            if (
                len(found) > 1
                or (found and found[0][0] not in masks)
                or (record and found != [(record["mask_id"],)])
            ):
                raise ValueError("Ambiguous or changed camera geometry")
            assignments[name] = found[0][0] if found else None
    return assignments, masks


def versions():
    return {
        p.name: sha256_file(p)
        for p in map(
            Path,
            (
                __file__,
                nested.__file__,
                area.__file__,
                area.geometry.__file__,
                replay.__file__,
                summary.__file__,
            ),
        )
    } | e8.sources()


def single_run(runs, seed, pair):
    return runs / "risk" / (str(seed) + "-" + ("outer" if pair is None else str(pair)) + ".json")


@torch.no_grad()
def evaluate(data, model, heads, human, source, history, assignments, masks, control=None):
    rows = []
    for batch, x, age, _ in temporal.batches(data, model, source, history):
        scores = replay.control_scores(x, age, heads)
        for i, name in enumerate(batch["sample_id"]):
            j = len(rows)
            record = data.records[j]
            if name != record["sample_id"] or batch["split_group"][i] != record["split_group"]:
                raise ValueError("Target order mismatch")
            mask = assignments[name]
            view = None if mask is None else camera(x[i], scores[CURRENT][i], scores[TEMPORAL][i], masks[mask])
            keep, truth = e8.native_truth(human, record)
            counts = {}
            fixed = None
            for arm, target in zip((BASE, CURRENT, TEMPORAL), REFERENCES, strict=True):
                raw = replay.native_scores(scores[arm], i, keep)
                free, routed, fixed = e8.classify(raw, truth, fixed)
                counts[target] = free if arm == BASE else routed
            row = dict(
                name=name,
                group=record["split_group"],
                age=int(age[i]),
                era=record["camera_era"],
                mask=mask,
                camera=view,
                counts=counts,
            )
            summary.verify_counts(row, REFERENCES)
            if control is not None:
                ref = control["frames"][j]
                if any(row[k] != ref[k] for k in ("name", "group", "age", "era")) or any(
                    counts[k] != ref["counts"][k] for k in REFERENCES
                ):
                    raise ValueError("Outer prediction changed")
            rows.append(row)
    if len(rows) != len(data) or (control is not None and len(rows) != len(control["frames"])):
        raise ValueError("Incomplete prediction stream")
    return rows


def extract(human, source, database, runs, seed, pair=None, controls=None):
    if seed not in folds.SEEDS or (pair is None) == (controls is None):
        raise ValueError("Specify seed and either a pair index or the original validation controls")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    digest = versions()
    rows, plan, history = nested.context(human, source, database)
    assignments, masks = geometry(database, history)
    receipt = dict(
        seed=seed,
        pair=pair,
        versions=digest,
        plan=e8.PLAN_SHA,
        manifest=e8.MANIFEST_SHA,
        geometry=folds.fingerprint(assignments),
        masks=area.MASKS_SHA,
        runtime_eligible=False,
        final_test_used=False,
        groups=[],
    )
    if pair is None:
        folders = replay.trial_folders(runs, seed)
        targets = []
        for i in range(folds.FOLDS):
            split = folds.partition(human, i)
            targets.append((i, split["evaluation"]))
        targets.append((None, None))
    else:
        split = nested.inner_split(rows, plan, nested.PAIRS[pair])
        model, heads, checkpoint = nested.load(runs, seed, split)
        targets = zip(split["omitted"], split["excluded"], strict=True)
    for fold, names in targets:
        control = None
        proof = None
        data = folds.dataset(human, names) if fold is not None else e8.validate_assets(human)
        if pair is None:
            if fold is not None:
                model, _, checkpoint = e8.fold_model(runs, folds.partition(human, fold), seed)
                folder = folders[fold]
            else:
                path = controls / f"cosine-{seed}" / "last.pt"
                checkpoint = summary.E4_COSINE[seed]
                if sha256_file(path) != checkpoint:
                    raise ValueError("Unexpected validation checkpoint")
                model, _ = load_checkpoint(path)
                folder = folders[-1]
            control, heads = replay.load_controls(folder, seed, fold, checkpoint, nested.HEADS)
            proof = sha256_file(folder / "trial.json")
        result = evaluate(data, model, heads, human, source, history, assignments, masks, control)
        receipt["groups"].append(dict(fold=fold, checkpoint=checkpoint, reference=proof, frames=result))
        print(seed, pair, fold, len(result), flush=True)
    if versions() != digest:
        raise ValueError("Inputs changed during evaluation")
    path = single_run(runs, seed, pair)
    path.parent.mkdir(exist_ok=True)
    with path.open("x") as stream:
        json.dump(receipt, stream, separators=(",", ":"), allow_nan=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("human", "source", "database", "runs"):
        cli.add_argument("--" + arg, required=True, type=Path)
    cli.add_argument("--seed", type=int, choices=folds.SEEDS, required=True)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--pair", type=int, choices=range(len(nested.PAIRS)))
    group.add_argument("--controls", type=Path)
    extract(**vars(cli.parse_args()))
