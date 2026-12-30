"""Replay the bounded current-only and clock-free temporal estimates together, offline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval import coc_cold_start as cold, coc_e8 as e8, coc_risk_inputs as inputs
from ml.eval import coc_sky_report as sky, coc_transfer_correction as transfer, coc_trex as evidence
from ml.train import coc_folds as folds, coc_noage as study, coc_temporal as temporal
from ml.train import coc_transfer_correction as correction


def adjusted_scores(logits, head):
    """Return sky scores for measurement. The original RGB model alone determines visibility."""
    values = logits.movedim(0, -1).numpy()
    before, after, delta = head.predict(values)
    result = logits.clone()
    # Form the signed margin in double precision as in the correction.
    result[0].zero_()
    result[1] = torch.from_numpy(values[..., 1].astype(float) - values[..., 0] + delta)
    visible = before != 2
    if not np.array_equal((result[1].numpy() > 0)[visible], after[visible]):
        raise ValueError("Bounded decision changed in conversion")
    return result


def correction_for(folder, seed, fold, split, base):
    receipt = json.loads((folder / "development.json").read_text())
    rows = folder / "development.jsonl"
    if (receipt["sources"] != transfer.sources() or receipt["seed"] != seed
            or receipt["plan"] != e8.PLAN_SHA or receipt["split"] != folds.SPLIT_SHA
            or receipt["counts"] != sha256_file(rows)
            or any(receipt[k] != v for k, v in transfer.FLAGS.items())):
        raise ValueError("Wrong transfer experiment")
    spec = receipt["folds"][fold]
    expected = set(range(folds.FOLDS)) - {fold}
    if (spec["fold"] != fold or spec["test_model"] != base
            or len(spec["training_models"]) != len(expected)
            or {k["fold"] for k in spec["training_models"]} != expected
            or any(set(k["omitted"]) != {fold, k["fold"]} for k in spec["training_models"])):
        raise ValueError("Correction trained on the evaluation fold")
    selected = [r for r in map(json.loads, rows.read_text().splitlines()) if r["fold"] == fold]
    checks = {r["name"]: r for r in selected}
    if len(checks) != len(selected) or checks.keys() != set(split["evaluation"]):
        raise ValueError("Wrong paired correction cohort")
    return correction.Correction(**spec["head"]), checks


def measure(base, single, timed, mask, ref):
    include = ref["history"] == "paired"
    if include != (timed is not None):
        raise ValueError("History route changed")
    if mask is None:
        if include or ref["camera"] is not None:
            raise ValueError("Missing registered aperture")
        return dict(bounded=None, joint=None)
    bounded = sky.measure(base, single, mask, single)
    combined = sky.measure(base, timed, mask, single) if include else bounded
    for view in (bounded, combined):
        if (any(view[k] != ref["camera"][k] for k in ("blocked", "visible", "support"))
                or not np.allclose(view["rgb_features"], ref["camera"]["rgb_features"], rtol=0, atol=1e-6)):
            raise ValueError("Changed RGB visibility or review input")
        view["rgb_features"] = ref["camera"]["rgb_features"]
    return dict(bounded=bounded, joint=combined)


def paired_predictions(fit, ordered, refs, source, history, rgb, model):
    """Use the same ordered batches as the independent temporal replay.

    Evaluating one prior at a time can change floating point reductions and
    flip the low-margin flag for a pixel near the uncertainty boundary.
    """
    names = [k for k in ordered if refs[k]["history"] == "paired"]
    if not names:
        return {}
    result = {}
    for batch, x, ages, _ in temporal.batches(folds.dataset(fit, names), rgb, source, history):
        scores = model(x.movedim(1, -1)).movedim(-1, 1)
        for name, age, logits in zip(batch["sample_id"], ages.tolist(), scores, strict=True):
            if refs[name]["age"] != age or not 0 < age <= temporal.MAX_AGE:
                raise ValueError("Predecessor age changed")
            result[name] = logits
    if list(result) != names:
        raise ValueError("Changed paired cohort")
    return result


@torch.inference_mode()
def run(fit, legacy, registered, database, models, corrections, seed, fold, out):
    if out.exists():
        raise FileExistsError(out)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    reference = json.loads(evidence.checked(registered, cold.REPLAY_SHA))
    refs = {r["name"]: r for r in reference["frames"] if r["seed"] == seed and r["fold"] == fold}
    split = folds.partition(fit, fold)
    data = folds.dataset(fit, split["evaluation"])
    rgb, _, base = e8.fold_model(legacy / "ibr99", split, seed)
    root = models / str(seed) / str(fold)
    meta = json.loads((root / "receipt.json").read_text())
    if meta["base"] != base or meta["trial"] != reference["trials"][f"{seed}-{fold}"]:
        raise ValueError("Wrong age-independent model")
    model = study.load(root, seed, fold)
    folder = corrections / str(seed)
    head, counts = correction_for(folder, seed, fold, split, base)
    source = legacy / "ibr94-source"
    history = json.loads(evidence.checked(source / "manifest.json", e8.MANIFEST_SHA))
    history = {name: history[name] for name in refs}
    assignments, masks = inputs.geometry(database, history)
    paired = paired_predictions(fit, split["evaluation"], refs, source, history, rgb, model)
    rows = []
    for batch, original in transfer.batches(rgb, data):
        for i, name in enumerate(batch["sample_id"]):
            ref = refs[name]
            base_logits = original[i]
            single = adjusted_scores(base_logits, head)
            visible = base_logits.argmax(0) != 2
            count = int(((single[1] > single[0]) & visible).sum())
            if count != counts[name]["methods"]["bounded"]["cloud"] or int(visible.sum()) != counts[name]["visible"]:
                raise ValueError("Full-grid bounded estimate changed")
            views = measure(base_logits, single, paired.get(name), masks.get(assignments[name]), ref)
            rows.append(dict(name=name, **views))
    if [r["name"] for r in rows] != split["evaluation"]:
        raise ValueError("Incomplete combined replay")
    write_json(out, dict(seed=seed, fold=fold, rows=rows, code=sha256_file(__file__), registered=cold.REPLAY_SHA,
                         noage=sha256_file(root / "receipt.json"),
                         bounded=sha256_file(folder / "development.json"), runtime_eligible=False,
                         final_test_used=False))
    print("Joint replay", seed, fold, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("fit", "legacy", "registered", "database", "models", "corrections", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=folds.SEEDS, required=True)
    parser.add_argument("--fold", type=int, choices=range(folds.FOLDS), required=True)
    run(**vars(parser.parse_args()))
