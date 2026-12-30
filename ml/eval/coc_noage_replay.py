"""Offline E8 replay on the same verified pairs, with the frozen current-only fallback."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval import coc_cold_start as cold, coc_e8 as e8, coc_replay as replay
from ml.eval import coc_risk_inputs as inputs, coc_sky_replay as capture, coc_sky_report as sky
from ml.eval import coc_trex as evidence
from ml.train import coc_folds as folds, coc_nested as nested, coc_noage as study
from ml.train import coc_residual as residual, coc_temporal as temporal


ARMS = ("original", "current", "archived", "clock", "noage", "duplicate_prior")
POLICIES = ("archived", "clock", "noage")


def predictions(x, ages, heads):
    """All rows here must already have eligible history. No intervention changes its route."""
    if not ((ages > 0) & (ages <= temporal.MAX_AGE)).all():
        raise ValueError("Expected authentic predecessor ages")
    if not torch.equal(x[:, -1, 0, 0], ages / temporal.MAX_AGE):
        raise ValueError("Elapsed time changed")
    features = x.movedim(1, -1)
    scores = {k: h(features).movedim(-1, 1) for k, h in heads.items()}
    scores["original"] = x[:, :3]
    altered = features.clone()
    for age in (3., 336., 1200.):
        altered[..., -1] = age / temporal.MAX_AGE
        if not torch.equal(heads["noage"](altered).movedim(-1, 1), scores["noage"]):
            raise ValueError("New predictions still depend on elapsed time")
    # Diagnostic substitution only. Recompute joint inputs including correlation.
    same = residual.history_control(x, ages, "duplicate")
    scores["duplicate_prior"] = heads["noage"](same.movedim(1, -1)).movedim(-1, 1)
    if set(scores) != set(ARMS) or any(not torch.isfinite(t).all() for t in scores.values()):
        raise ValueError("Missing or nonfinite predictions")
    return scores


def evaluate_one(scores, index, keep, truth, mask, reference):
    """Native annotation comparisons and camera-grid quantities have different denominators."""
    counts, views, blocked = {}, {}, None
    for key in ARMS:
        native = replay.native_scores(scores[key], index, keep)
        _, counts[key], blocked = e8.classify(native, truth, blocked)
        views[key] = sky.measure(scores["original"][index], scores[key][index], mask,
                                 scores["current"][index])
    for key, field in (("original", "original"), ("current", "routed_weighted_current"),
                       ("archived", "guarded")):
        if counts[key] != reference["counts"][field]:
            raise ValueError("Existing native confusion matrix changed")
    archived = reference["camera"]
    if (not archived or archived["visible"] <= 0
            or any(views["archived"][k] != archived[k] for k in
                   ("support", "visible", "blocked", "cloud", "current_cloud", "uncertain", "different"))
            or not np.allclose(views["archived"]["rgb_features"], archived["rgb_features"],
                               rtol=0., atol=1.e-6)):
        raise ValueError("Frozen camera replay changed")
    # Small floating differences in batch reductions may affect review scores.
    # Require exact integer counts, log the delta, and reuse the pinned features.
    drift = max(abs(a-b) for a, b in zip(views["archived"]["rgb_features"], archived["rgb_features"], strict=True))
    for view in views.values():
        if (view["visible"] != archived["visible"] or view["blocked"] != archived["blocked"]
                or view["current_cloud"] != archived["current_cloud"]):
            raise ValueError("Changed obstruction or fallback")
        # Use the registered RGB-only review vector even across platforms.
        view["rgb_features"] = archived["rgb_features"]
    return dict(counts=counts, views=views, max_rgb_delta=drift)


@torch.inference_mode()
def run(fit, legacy, registered, database, models, seed, fold, out):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    if out.exists():
        raise FileExistsError(out)
    old = json.loads(evidence.checked(registered, cold.REPLAY_SHA))
    source, runs = legacy / "ibr94-source", legacy / "ibr99"
    split = folds.partition(fit, fold)
    model, _, base = e8.fold_model(runs, split, seed)
    folder = runs / "cv" / f"{seed}-{fold}"
    trial = old["trials"][folder.name]
    trained = models / str(seed) / str(fold)
    receipt = json.loads((trained / "receipt.json").read_text())
    if (trial != sha256_file(folder / "trial.json") or receipt["trial"] != trial
            or receipt["base"] != base or receipt["ordered_names"] != folds.fingerprint(split["fit"])):
        raise ValueError("Unmatched development trial")
    _, controls = replay.load_controls(folder, seed, fold, base, nested.HEADS)
    heads = {k: study.load(trained, seed, fold, arm=k) for k in ("clock", "noage")}
    heads.update(current=controls["weighted_current"], archived=controls["weighted_temporal"])
    refs = {r["name"]: r for r in old["frames"] if r["seed"] == seed and r["fold"] == fold}
    if set(split["evaluation"]) != refs.keys():
        raise ValueError("Different outer evaluation population")
    # The learned models can only change previously verified pairs. Keep
    # the other 479 decisions in the later full-population policy replay.
    names = [k for k in split["evaluation"] if refs[k]["history"] == "paired"]
    data = folds.dataset(fit, names)
    history = json.loads(evidence.checked(source / "manifest.json", e8.MANIFEST_SHA))
    assignments, masks = inputs.geometry(database, {name: history[name] for name in names})
    rows = []
    for batch, x, ages, _ in temporal.batches(data, model, source, history):
        scores = predictions(x, ages, heads)
        for i, name in enumerate(batch["sample_id"]):
            entry, ref = history[name], refs[name]
            record = data.records[len(rows)]
            shape = assignments[name]
            now, prior, expected = capture.metadata(
                name, batch["image"][i], x[i, temporal.CURRENT+3:temporal.CURRENT+6], entry, shape)
            link = capture.reference(fit, source, record, entry, shape)
            area = sky.CameraMask(capture.CAMERA, shape, masks[shape])
            if (name != record["sample_id"] or record["split_group"] != ref["group"]
                    or int(ages[i]) != ref["age"] or not sky.verified_area(now, area)
                    or sky.verified_reason(now, prior, expected, link) != "paired"):
                raise ValueError("Unverified pair or geometry")
            keep, truth = e8.native_truth(fit, record)
            result = evaluate_one(scores, i, keep, truth, area.active, ref)
            rows.append(dict(name=name, age=ref["age"], group=ref["group"], **result))
    if names != [r["name"] for r in rows]:
        raise ValueError("Incomplete eligible cohort")
    write_json(out, dict(dev_only=True, runtime_eligible=False, final_test_used=False,
                         seed=seed, fold=fold, registered=cold.REPLAY_SHA, code=sha256_file(__file__),
                         model_receipt=sha256_file(trained / "receipt.json"), rows=rows))
    print(seed, fold, len(rows), "verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("fit", "legacy", "registered", "database", "models", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=folds.SEEDS, required=True)
    parser.add_argument("--fold", type=int, choices=range(folds.FOLDS), required=True)
    run(**vars(parser.parse_args()))
