"""Replay the frozen bounded correction on development folds and on KHOnet."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ml.coc import IGNORE_INDEX
from ml.data_pipeline.public_common import sha256_file, write_json, write_jsonl
from ml.eval import coc_area_bounds, coc_e8, coc_external, coc_kho, coc_kho_inputs
from ml.eval import coc_kho_intervention, coc_kho_metrics, coc_replay, coc_sky_report
from ml.train import coc_folds, coc_nested, coc_residual
from ml.train import coc_transfer_correction as correction

ARMS = ("original", "weighted_current", "bounded")
BOOTSTRAP_SEED = 126
BOOTSTRAP_DRAWS = 1000
FLAGS = dict(runtime_eligible=False, calibration_used=False, validation_used=False,
             final_test_used=False)


@torch.inference_mode()
def batches(model, data):
    for batch in DataLoader(data, batch_size=coc_folds.BATCH, num_workers=0):
        rgb = batch["image"]
        logits = model(rgb)
        if not coc_sky_report.finite_logits(logits, (len(rgb), 3, coc_folds.SIZE, coc_folds.SIZE)):
            raise ValueError("Unexpected RGB model output")
        yield batch, logits


def sample(model, data, chosen):
    rows = []
    for batch, logits in batches(model, data):
        for name, group, z, truth in zip(batch["sample_id"], batch["split_group"],
                                        logits.movedim(1, -1), batch["mask"], strict=True):
            x, y = correction.training_pixels(z.numpy(), truth.numpy(), chosen[name].numpy())
            rows.append((name, (group, x, y)))
    if [name for name, _ in rows] != [row["sample_id"] for row in data.records]:
        raise ValueError("Training score roster changed")
    return rows


def fraction(cloud, visible):
    return cloud / visible if visible else None


def evaluated_frame(logits, old_logits, truth, head):
    """Record pixel and fraction comparisons before any reporting guards."""
    original, bounded, shift = head.predict(logits)
    visible = original != 2
    old = np.where(visible, old_logits[..., 1] > old_logits[..., 0], 2)
    predictions = dict(zip(ARMS, (original, old, bounded), strict=True))
    labeled = truth != IGNORE_INDEX
    if not np.isin(truth, [0, 1, 2, IGNORE_INDEX]).all():
        raise ValueError("Unknown annotation")
    truth_counts = np.bincount(truth[labeled], minlength=3).tolist()
    known_sky = truth < 2
    matched = known_sky & visible
    total = truth.size
    sky = int(visible.sum())
    matched_n = int(matched.sum())
    counts = {}
    for name, pred in predictions.items():
        if not np.array_equal(pred != 2, visible):
            raise ValueError("RGB obstruction changed")
        counts[name] = dict(
            confusion=np.bincount(3 * truth[labeled] + pred[labeled], minlength=9).tolist(),
            cloud=int((pred == 1).sum()),
            matched_cloud=int((pred[matched] == 1).sum()),
            correct=int((pred[known_sky] == truth[known_sky]).sum()),
        )
    changed = original != bounded
    return dict(
        size=total, counts=truth_counts, visible=sky, matched=matched_n,
        matched_truth_cloud=int((truth[matched] == 1).sum()),
        bounds=coc_area_bounds.bounds(truth_counts, total)["cloud_range"],
        unannotated=total - int(labeled.sum()), methods=counts,
        active_visible=int(np.count_nonzero(shift)),
        changed=int(changed.sum()),
        changed_visible_labeled=int((changed & known_sky).sum()),
        recovered=int((changed & known_sky & (bounded == truth)).sum()),
        harmed=int((changed & known_sky & (original == truth)).sum()),
    )


@torch.inference_mode()
def evaluate(data, model, old, head, fold):
    rows = []
    for batch, logits in batches(model, data):
        old_logits = coc_sky_report.current_only(old, batch["image"], logits)
        if old_logits is None:
            raise ValueError("Could not replay E8 weighted_current")
        for name, group, z, prior, truth in zip(
            batch["sample_id"], batch["split_group"], logits.movedim(1, -1),
            old_logits.movedim(1, -1), batch["mask"], strict=True,
        ):
            rows.append(dict(name=name, group=group, fold=fold,
                             **evaluated_frame(z.numpy(), prior.numpy(), truth.numpy(), head)))
    if [row["name"] for row in rows] != [row["sample_id"] for row in data.records]:
        raise ValueError("Evaluation score roster changed")
    return rows


def sources():
    # The trainer and evaluator share a basename. Retain the package path
    # so neither can overwrite the other's digest in the experiment receipt.
    files = [Path(module.__file__) for module in (
        correction, coc_folds, coc_nested, coc_e8, coc_external, coc_residual, coc_replay,
        coc_sky_report, coc_area_bounds, coc_kho, coc_kho_inputs, coc_kho_intervention, coc_kho_metrics,
    )] + [Path(__file__)]
    return {"/".join(p.parts[-2:]): sha256_file(p) for p in files}


def development(human, legacy, seed, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    runs = legacy / "ibr99"
    roster, plan = coc_folds.roster(human)
    if coc_folds.fingerprint(plan) != coc_e8.PLAN_SHA:
        raise ValueError("Unrecognized E8 plan")
    names = [r["sample_id"] for r in roster]
    splits = [coc_folds.partition(human, f) for f in range(coc_folds.FOLDS)]
    datasets = [coc_folds.dataset(human, split["evaluation"]) for split in splits]
    chosen = coc_residual.selection(names)
    sources_before = sources()
    nested = {}
    for a, b in coc_nested.PAIRS:
        split = coc_nested.inner_split(roster, plan, (a, b))
        model, _, sha = coc_nested.load(runs, seed, split)
        for f in (a, b):
            nested[a, b, f] = (sha, sample(model, datasets[f], chosen))
        print(f"{seed} leave-{a}-{b}-out scores", flush=True)

    trial_receipts, frames, out_of_fold, fold_models = [], [], {}, {}
    for outer, (split, data) in enumerate(zip(splits, datasets, strict=True)):
        fit_rows, ids = {}, []
        for f in range(coc_folds.FOLDS):
            if f == outer:
                continue
            a, b = sorted((outer, f))
            sha, inner_rows = nested[a, b, f]
            ids.append(dict(fold=f, omitted=[a, b], checkpoint=sha))
            fit_rows.update(inner_rows)
        if set(fit_rows) != set(split["fit"]) or set(fit_rows).intersection(split["evaluation"]):
            raise ValueError("Training and held-out development episodes must be disjoint")
        head, fit_receipt = correction.fit([fit_rows[name] for name in split["fit"]])
        model, _, sha = coc_e8.fold_model(runs, split, seed)
        controls = runs / "cv" / f"{seed}-{outer}"
        legacy_trial, heads = coc_replay.load_controls(controls, seed, outer, sha, ["weighted_current"])
        frames.extend(evaluate(data, model, heads["weighted_current"], head, outer))
        out_of_fold.update(sample(model, data, chosen))
        fold_models[outer] = sha
        trial_receipts.append(dict(fold=outer, training=fit_receipt, head=asdict(head),
                                   training_models=ids, test_model=sha, legacy_head=legacy_trial["heads"]))
        print(f"{seed} outer {outer} evaluated", flush=True)
    if len(frames) != len(names) or out_of_fold.keys() != set(names):
        raise ValueError("Incomplete development evaluation")
    # This fit is for a separate camera diagnostic. No same-camera fold metric uses this head.
    head, fit_receipt = correction.fit([out_of_fold[name] for name in names])
    if sources() != sources_before:
        raise ValueError("Experiment sources changed")
    path = out / "development.jsonl"
    write_jsonl(path, frames)
    write_json(out / "development.json", dict(
        seed=seed, plan=coc_e8.PLAN_SHA, split=coc_folds.SPLIT_SHA, **FLAGS, sources=sources_before,
        records=sha256_file(human / "records.jsonl"), manifest=sha256_file(human / "manifest.json"),
        counts=sha256_file(path), folds=trial_receipts, training_for_external=fit_receipt,
        head_for_external=asdict(head), external_fit_models=fold_models,
    ))


def external(archive, previous, legacy, inputs, seed, out):
    report = json.loads((out / "development.json").read_bytes())
    if (report["seed"] != seed or report["sources"] != sources()
            or report["counts"] != sha256_file(out / "development.jsonl")
            or any(report[k] != v for k, v in FLAGS.items())):
        raise ValueError("Invalid cross-fitted external adjustment")
    head = correction.Correction(**report["head_for_external"])
    roster = coc_kho.roster(archive)
    ref, original = coc_kho_inputs.reference(previous, seed, roster)
    _, _, identity = coc_external.load(legacy, seed)
    directory = inputs / str(seed)
    names = coc_kho_intervention.read_cache(directory, seed, identity, original)
    if (len(names) != coc_kho_inputs.N
            or set(names) != {k for k, v in roster.items() if v["class_in_tar"].endswith("NoAurora")}
            or len(set(names)) != len(names)):
        raise ValueError("Unexpected fixed KHOnet cohort")
    logits = np.load(directory / "logits.npy", mmap_mode="r")
    if logits.dtype != np.float32 or logits.shape != (len(names), coc_kho_inputs.PIXELS, 3):
        raise ValueError("Unrecognized cache format")
    rows = []
    for i, (name, z) in enumerate(zip(names, logits, strict=True)):
        before, after, shift = head.predict(z)
        n, old, new, base = int((before != 2).sum()), ref[name], int((after == 1).sum()), int((before == 1).sum())
        if not n or n != old["visible"] or base != old["cloud"]["original"]:
            raise ValueError("KHOnet cached RGB class counts changed")
        rows.append(dict(
            id=name, label=roster[name]["class_in_tar"], visible=n,
            changed=int((after != before).sum()), active_visible=int(np.count_nonzero(shift)),
            cloud=dict(original=base, weighted_current=old["cloud"]["current"], bounded=new),
        ))
        if i % 2000 == 0:
            print(f"{seed} KHOnet {i + 1} / {len(names)}", flush=True)
    path = out / "khonet.jsonl"
    write_jsonl(path, rows)
    write_json(out / "khonet.json", dict(
        seed=seed, model=identity, counts=sha256_file(path), fit=sha256_file(out / "development.json"),
        source=original["counts"], cache=sha256_file(directory / "receipt.json"),
        archive=coc_kho.TAR_SHA, index=coc_kho.INDEX_SHA, primary_aperture=coc_external.PRIMARY,
        **FLAGS,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--legacy", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=coc_folds.SEEDS, required=True)
    step = parser.add_subparsers(dest="command", required=True)
    step.add_parser("development").add_argument("--human", type=Path, required=True)
    transfer = step.add_parser("external")
    for key in ("archive", "previous", "inputs"):
        transfer.add_argument("--" + key, type=Path, required=True)
    args = vars(parser.parse_args())
    action = {"development": development, "external": external}[args.pop("command")]
    action(**args)
