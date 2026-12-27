"""Shared frozen E8 replay and assessment for development diagnostics."""

from __future__ import annotations

import argparse
from itertools import islice
import json
from pathlib import Path

import numpy as np
import torch

from ml.coc.checkpoint import load_checkpoint
from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_e8 as e8, coc_e8_summary as summary, coc_native
from ml.train import coc_folds as folds, coc_residual as residual, coc_temporal as e7


def load_controls(folder, seed, fold, checkpoint, head_names):
    """Check the E8 trial and load only the heads this replay needs."""
    report = json.loads((folder / "trial.json").read_text())
    if (report["seed"] != seed or report["fold"] != fold or report["base"] != checkpoint
            or not summary.source_matches(report["source"]) or report["plan"] != e8.PLAN_SHA
            or report["manifest"] != e8.MANIFEST_SHA or report["runtime_eligible"] is not False
            or report["final_test_used"] is not False
            or sha256_file(folder / "heads.pt") != report["heads"]):
        raise ValueError("Wrong E8 controls")
    state = torch.load(folder / "heads.pt", map_location="cpu", weights_only=True)
    heads = {}
    for name in head_names:
        head = residual.Head(name.rsplit("_", 1)[-1])
        head.load_state_dict(state[name])
        heads[name] = head.eval()
    return report, heads


def native_batches(data, human, source, history, model, frames):
    """Pair the E7 feature batches with their frozen, native evaluation targets."""
    if len(frames) != len(data):
        raise ValueError("Incomplete E8 reference roster")
    offset = 0
    for batch, features, ages, _ in e7.batches(data, model, source, history):
        targets = []
        for i, name in enumerate(batch["sample_id"]):
            j = offset + i
            if j >= len(frames):
                raise ValueError("Unexpected E8 target")
            record, row = data.records[j], frames[j]
            if (name != record["sample_id"] or name != row["name"] or row["age"] != int(ages[i])
                    or row["group"] != batch["split_group"][i]):
                raise ValueError("Unmatched E8 target")
            keep, truth = e8.native_truth(human, record)
            targets.append((record, row, keep, truth))
        yield batch, features, ages, targets
        offset += len(targets)
    if offset != len(frames):
        raise ValueError("Incomplete replay")


def native_scores(logits, i, keep):
    return coc_native.project(logits[i:i+1], (512, 512), "bilinear")[0].permute(1, 2, 0)[keep]


def control_scores(features, ages, heads):
    """Use the original and learned logits, skipping the synthetic E8 controls."""
    return dict(islice(residual.predict(features, ages, heads), 1 + len(heads)))


def checked_counts(scores, truth, reference, obstruction=None):
    free, routed, fixed = e8.classify(scores, truth, obstruction)
    if (free if obstruction is None else routed) != reference:
        raise ValueError("E8 native classifications failed to reproduce")
    return fixed


def source_receipt(study_file, dependencies=()):
    return {
        "source": sha256_file(Path(study_file)),
        "replay_source": sha256_file(Path(__file__)),
        **{name: sha256_file(Path(path)) for name, path in dependencies},
    }


def trial_folders(runs, seed):
    return ([runs / "cv" / f"{seed}-{fold}" for fold in range(folds.FOLDS)]
            + [runs / "validation" / str(seed)])


def run_trial(human, source, database, controls, runs, seed, *,
              name, study_file, replay, dependencies=()):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    rows, plan = folds.roster(human)
    if folds.fingerprint(plan) != e8.PLAN_SHA or seed not in folds.SEEDS:
        raise ValueError("Unexpected fold assignment or model seed")
    train = folds.dataset(human, [row["sample_id"] for row in rows])
    validation = e8.validate_assets(human)
    history = e7.check_history(source, database, train, validation, e8.MANIFEST_SHA)
    provenance = source_receipt(study_file, dependencies)
    frames, receipts = [], []
    folders = trial_folders(runs, seed)
    for fold, folder in enumerate(folders[:-1]):
        split = folds.partition(human, fold)
        model, _, checkpoint = e8.fold_model(runs, split, seed)
        targets = folds.dataset(human, split["evaluation"])
        frames.extend(replay(targets, human, source, history, model, folder, seed, fold, checkpoint))
        receipts.append(sha256_file(folder / "trial.json"))
        print(seed, fold, len(frames), flush=True)
    path = controls / f"cosine-{seed}" / "last.pt"
    checkpoint = summary.E4_COSINE[seed]
    if sha256_file(path) != checkpoint:
        raise ValueError("Unexpected E4 checkpoint")
    model, _ = load_checkpoint(path)
    folder = folders[-1]
    extra = replay(validation, human, source, history, model, folder, seed, None, checkpoint)
    receipts.append(sha256_file(folder / "trial.json"))
    result = dict(seed=seed, **provenance, receipts=receipts, cv=frames, validation=extra,
                  final_test_used=False, runtime_eligible=False)
    out = runs / name
    out.mkdir(exist_ok=True)
    with (out / f"{seed}.json").open("x") as stream:
        json.dump(result, stream, allow_nan=False, separators=(",", ":"))
        stream.write("\n")


def load_receipt(runs, name, seed, provenance):
    report = json.loads((runs / name / f"{seed}.json").read_text())
    expected = [sha256_file(folder / "trial.json") for folder in trial_folders(runs, seed)]
    if (report.get("seed") != seed or any(report.get(key) != value for key, value in provenance.items())
            or report.get("receipts") != expected or report.get("runtime_eligible") is not False
            or report.get("final_test_used") is not False):
        raise ValueError(f"{name} replay receipt mismatch")
    return report


def match_frames(frames, targets, history):
    """Use the frozen E8 order and metadata to validate replay rows."""
    by_name = {row["name"]: row for row in frames}
    if len(frames) != len(targets) or len(by_name) != len(targets):
        raise ValueError("Wrong E8 replay evaluation size")
    ordered = []
    for target in targets:
        name = target["sample_id"]
        row = by_name.get(name)
        age = (history[name] or {}).get("seconds", 0)
        if (row is None or (row["group"], row["era"], row["age"], row["change"])
                != (target["split_group"], target["camera_era"], age, target["change"])):
            raise ValueError("E8 replay target metadata changed")
        ordered.append(row)
    return ordered


def assess(human, source, runs, *, name, study_file, references, names, pairs,
           diagnostics=None, dependencies=()):
    provenance = source_receipt(study_file, dependencies)
    trials = [load_receipt(runs, name, seed, provenance) for seed in folds.SEEDS]
    reports = {}
    for partition in ("cv", "validation"):
        validation = partition == "validation"
        rows, reference_names, reference_counts, history = summary.collect(human, source, runs, validation)
        frames = [match_frames(trial[partition], rows, history) for trial in trials]
        counts = np.array([[summary.verify_counts(row, names) for row in view] for view in frames])
        if not np.array_equal(counts[:, :, :len(references)],
                              reference_counts[:, :, [reference_names.index(key) for key in references]]):
            raise ValueError("E8 baseline counts changed")
        report = summary.summarize(rows, names, counts, history, validation, extra_pairs=pairs)
        if diagnostics is not None:
            report.update(diagnostics(report, frames, history))
        reports[partition] = report
    with (runs / f"{name}.json").open("x") as stream:
        json.dump(dict(reports, seeds=folds.SEEDS, runtime_eligible=False, final_test_used=False),
                  stream, indent=2, allow_nan=False)
        stream.write("\n")


def cli(description, study, assess_study):
    parser = argparse.ArgumentParser(description=description)
    for arg in ("human", "source", "runs"):
        parser.add_argument("--" + arg, type=Path, required=True)
    sub = parser.add_subparsers(dest="operation", required=True)
    trial = sub.add_parser("trial")
    trial.add_argument("--database", type=Path, required=True)
    trial.add_argument("--controls", type=Path, required=True)
    trial.add_argument("--seed", type=int, choices=folds.SEEDS, required=True)
    sub.add_parser("assess")
    args = vars(parser.parse_args())
    action = study if args.pop("operation") == "trial" else assess_study
    action(**args)
