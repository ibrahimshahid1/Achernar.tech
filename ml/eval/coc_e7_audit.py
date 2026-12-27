"""Validation-only E7 replay and native paired transition forensics."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from ml.coc import CLASS_NAMES, IGNORE_INDEX
from ml.coc.checkpoint import load_checkpoint
from ml.coc.data import HumanCloudDataset, asset, inspect_human_dataset
from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_e5 as e5, coc_geometry_audit as geometry, coc_native as native, coc_temporal
from ml.eval.coc_episode_audit import DATES
from ml.eval.coc_episode_replay import RECEIPTS
from ml.eval.coc_history import MANIFEST_SHA
from ml.train import coc_temporal as detector

ARMS = coc_temporal.ARMS
SHAPE = (3,) * (len(ARMS) + 1)
CODES = 3 ** (len(ARMS) + 1)
GRID = (512, 512)
STRATA = {
    "all": ("all_labeled",),
    "geometry": ("outside", "edge", "interior"),
    "annotation_depth": ("rim", "core"),
    "current_luma": ("<.12", ".12-.30", ".30-.55", ".55-.85", ">=.85"),
    "luma_change": ("<.02", ".02-.06", ".06-.15", ">=.15"),
    "prior_class": tuple(CLASS_NAMES),
    "detail_alignment": ("<0", "0-.25", ".25-.55", ">=.55"),
    "alignment_and_luma_change": ("lower_alignment_higher_change", "lower_alignment_low_change",
                                  "high_alignment_higher_change", "high_alignment_low_change"),
    "original_c_margin": ("<-2", "-2 to -.5", "-.5 to 0", "0 to .5", ".5 to 2", ">=2"),
}
TRIAL_SHA = {
    17: "0c76486c299504d01d51b4e6493be21fab5507f2132171478b714074154d7309",
    18: "0d58d07cc1a4e9fe0ffa0038f7e62e0cf705f0d797e354fb78474381f62ea87e",
    19: "14c6c6ce7f3424d7e245fbd6d6f10ca1b12b5530a131380bea401ce6e41088d1",
}


def joint_codes(truth, decisions):
    """Encode only labeled pixels, in truth, then the frozen prediction order."""
    if decisions.shape != (len(ARMS), *truth.shape) or truth.ndim != 2:
        raise ValueError("Native transition grids do not align")
    valid = truth != IGNORE_INDEX
    labels = truth[valid]
    predicts = decisions[:, valid]
    if not np.isin(labels, (0, 1, 2)).all() or not np.isin(predicts, (0, 1, 2)).all():
        raise ValueError("Unknown class in transition grid")
    keys = labels.astype(np.int64)
    for pred in predicts:
        keys = 3 * keys + pred
    return keys, valid


def stratified_joint(keys, bins, size):
    if (keys.shape != bins.shape or keys.ndim != 1
            or np.any((bins < 0) | (bins >= size)) or np.any((keys < 0) | (keys >= CODES))):
        raise ValueError("Invalid paired transition stratum")
    return np.bincount(CODES * bins.astype(np.int64) + keys, minlength=size * CODES).reshape(size, CODES)


def marginal(tallies, *arms):
    """Return truth and named arm axes, in supplied arm order."""
    positions = [0, *(ARMS.index(arm) + 1 for arm in arms)]
    if len(positions) != len(set(positions)) or tallies.shape[-1] != CODES:
        raise ValueError("Incompatible joint counts or duplicate arm")
    cube = tallies.reshape(*tallies.shape[:-1], *SHAPE)
    start = tallies.ndim - 1
    summed = cube.sum(tuple(start+i for i in range(len(SHAPE)) if i not in positions))
    permutation = list(range(start)) + [start + sorted(positions).index(i) for i in positions]
    return summed.transpose(permutation)


def changes(pair):
    """Describe paired gains, losses, and their source/destination class."""
    if pair.shape != (3, 3, 3):
        raise ValueError("Expected truth × reference × new confusion transitions")
    sky, cloud, c = native.SKY, native.CLOUD, native.CONTAMINATION
    return {
        "recovered_tp_from_sky": int(pair[c, sky, c]),
        "recovered_tp_from_cloud": int(pair[c, cloud, c]),
        "lost_tp_to_sky": int(pair[c, c, sky]),
        "lost_tp_to_cloud": int(pair[c, c, cloud]),
        "new_sky_fp": int(pair[sky, :c, c].sum()),
        "new_cloud_fp": int(pair[cloud, :c, c].sum()),
        "removed_sky_fp": int(pair[sky, c, :c].sum()),
        "removed_cloud_fp": int(pair[cloud, c, :c].sum()),
    }


def residual_agreement(tallies):
    """Where current and history heads share or disagree on changed obstruction."""
    cube = marginal(tallies, "original", "current", "temporal", "reflected")
    c = native.CONTAMINATION
    additions = cube[:, :c, :, c, :]
    removals = cube[:, c, :, :c, :]
    return {
        "shared_additions_with_current": additions[:, :, c, :].sum((1, 2)).tolist(),
        "temporal_additions_without_current": additions[:, :, :c, :].sum((1, 2, 3)).tolist(),
        "temporal_only_additions_also_added_by_reflection": additions[:, :, :c, c].sum((1, 2)).tolist(),
        "shared_removals_with_current": removals[:, :c, :, :].sum((1, 2, 3)).tolist(),
        "temporal_removals_without_current": removals[:, c, :, :].sum((1, 2)).tolist(),
        "temporal_only_removals_also_removed_by_reflection": removals[:, c, :, :c].sum((1, 2)).tolist(),
    }


def validation(human, bulk, source):
    # Do not inspect training (including calibration), test, or teacher pixels.
    identity = inspect_human_dataset(human, verify_splits={"validation"})
    if identity["records_sha256"] != e5.RECORDS or sha256_file(source / "manifest.json") != MANIFEST_SHA:
        raise ValueError("Frozen native validation or predecessor roster changed")
    data = HumanCloudDataset(human, "validation", detector.SIZE)
    rows = data.records
    ids, zones = geometry.map_geometry(rows, bulk)
    cases = [{"sample_id": r["sample_id"], "episode": r["split_group"], "adapter_era": r["camera_era"],
              "mask_id": key} for r, key in zip(rows, ids, strict=True)]
    masks_sha = sha256_file(bulk / "geometry_masks.npz")
    assignments = geometry.check_geometry(cases, masks_sha)
    history = json.loads((source / "manifest.json").read_text())
    targets = []
    counts = np.zeros(3, dtype=np.int64)
    for row, case, region in zip(rows, cases, zones, strict=True):
        key = row["sample_id"]
        reference = history[key]
        if (not reference or reference["mask_id"] != case["mask_id"] or reference["previous_id"][:10] != key[:10]
                or not 0 < reference["seconds"] <= detector.MAX_AGE):
            raise ValueError(f"Frozen eligible E7 validation history changed: {key}")
        with Image.open(asset(human, row["mask"])) as image:
            mask = np.array(image)
        if mask.shape != GRID or not np.isin(mask, [0, 1, 2, IGNORE_INDEX]).all():
            raise ValueError("Invalid native truth")
        counts += np.bincount(mask[mask != IGNORE_INDEX], minlength=3)
        centers = np.logical_or.reduce([native.interior(np.where(mask == label, 2, IGNORE_INDEX))
                                      for label in range(3)])
        targets.append((case, mask, native.interior(mask), centers, region.repeat(4, 0).repeat(4, 1)))
    if len(rows) != 150 or len({c["episode"] for c in cases}) != 28 or counts.tolist() != e5.NATIVE_PIXELS:
        raise ValueError("Native validation support changed")
    return data, history, targets, {"records": identity["records_sha256"], "geometry": assignments,
                                    "geometry_masks": masks_sha, "history": MANIFEST_SHA}


def load_trials(runs, controls, assessment):
    if sha256_file(assessment) != RECEIPTS["assessment"]:
        raise ValueError("E5 baseline assessment changed")
    expected = json.loads(assessment.read_text())["trials"]
    reports = {}
    for seed in e5.SEEDS:
        folder = runs / str(seed)
        report_file = folder / "trial.json"
        if sha256_file(report_file) != TRIAL_SHA[seed]:
            raise ValueError("E7 report bytes changed")
        report = json.loads(report_file.read_text())
        baseline = controls / f"cosine-{seed}" / "last.pt"
        head_file = folder / "heads.pt"
        entry = expected[f"cosine-{seed}"]["artifact"]["checkpoints"]["last"]
        if (report["seed"] != seed or report["split"] != e5.SPLIT_SHA or report["runtime_eligible"]
                or report["final_test_used"] or report["manifest"] != MANIFEST_SHA
                or report["heads"] != sha256_file(head_file) or report["checkpoint"] != sha256_file(baseline)
                or report["checkpoint"] != entry["sha256"] or len(report["frames"]) != 150
                or report["train_sha256"] != sha256_file(Path(detector.__file__))
                or report["eval_sha256"] != sha256_file(Path(coc_temporal.__file__))):
            raise ValueError("Frozen E7 inputs changed")
        reports[seed] = report
    return reports


def map_examples(reports):
    """Choose diagnostic maps by the frozen raw-count attribution, before replay."""
    names = [row["name"] for row in reports[e5.SEEDS[0]]["frames"]]
    groups = [row["group"] for row in reports[e5.SEEDS[0]]["frames"]]
    counts = np.array([[r["counts"][arm][:9] for r in report["frames"] for arm in ARMS]
                       for report in reports.values()]).reshape(len(reports), len(names), len(ARMS), 3, 3).sum(0)
    selected = set()
    for in_four in (False, True):
        eligible = np.array([(name[:10] in DATES) == in_four for name in names])
        for left in ("original", "current"):
            a, b = (counts[:, ARMS.index(arm)] for arm in (left, "temporal"))
            c = native.CONTAMINATION
            fp_a, fp_b = a[:, :c, c].sum(1), b[:, :c, c].sum(1)
            weight = a[eligible, c, c].sum() / (a[eligible, c, :].sum() + fp_a[eligible].sum())
            scores = b[:, c, c] - a[:, c, c] - weight * (fp_b - fp_a)
            episode = defaultdict(float)
            for group, value, use in zip(groups, scores, eligible, strict=True):
                if use:
                    episode[group] += value
            chosen = sorted(episode, key=lambda g: (episode[g], g))[:(2 if in_four else 8)]
            for group in chosen:
                images = [i for i, g in enumerate(groups) if g == group]
                selected.add(names[min(images, key=lambda i: (scores[i], names[i]))])
            if in_four:
                selected.add(names[max(np.flatnonzero(eligible), key=lambda i: (scores[i], names[i]))])
    return sorted(selected)


def strata(geometry_zones, core, feature, original, valid):
    # Appearance/temporal bins use the fitted head's 128px receptive coordinates.
    # Only the scores are bilinearly lifted for classification and prior argmax.
    current = feature[3:6].numpy()
    luma = np.einsum("c,chw->hw", np.array([.299, .587, .114]), current)
    def tile(grid):
        return grid.repeat(4, 0).repeat(4, 1)[valid]

    difference = tile(feature[16].numpy())
    alignment = tile(feature[19].numpy())
    prior = native.project(feature[None, detector.CURRENT:detector.CURRENT+3], GRID, "bilinear")[0]
    margin = original[2] - original[:2].amax(0)
    return {
        "all": np.zeros(np.count_nonzero(valid), dtype=np.uint8),
        "geometry": geometry_zones[valid],
        "annotation_depth": core[valid],
        "current_luma": np.digitize(tile(luma), [.12, .30, .55, .85]),
        "luma_change": np.digitize(difference, [.02, .06, .15]),
        "prior_class": prior.argmax(0).numpy()[valid],
        "detail_alignment": np.digitize(alignment, [0, .25, .55]),
        "alignment_and_luma_change": 2 * (alignment >= .55) + (difference < .02),
        "original_c_margin": np.digitize(margin.numpy()[valid], [-2, -.5, 0, .5, 2]),
    }


@torch.no_grad()
def replay(data, root, source, runs, controls, assessment, threads):
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    dataset, history, targets, identity = validation(data, root, source)
    trials = load_trials(runs, controls, assessment)
    examples = map_examples(trials)
    values = {key: np.empty((len(e5.SEEDS), len(targets), len(labels), CODES), dtype=np.int32)
              for key, labels in STRATA.items()}
    maps, losses = {}, {}
    for s, seed in enumerate(e5.SEEDS):
        trial = trials[seed]
        state = torch.load(runs / str(seed) / "heads.pt", map_location="cpu", weights_only=True)
        if (state["base"], state["manifest"], state["seed"]) != (trial["checkpoint"], MANIFEST_SHA, seed):
            raise ValueError("Wrong E7 residual head")
        heads = []
        for name in ("current", "temporal"):
            head = detector.ResidualHead(name == "temporal")
            head.load_state_dict(state["research_e7"][name])
            heads.append(head.eval())
        model, _ = load_checkpoint(controls / f"cosine-{seed}" / "last.pt")
        index = 0
        loss_error = 0.
        for batch, feature, age, wrong in detector.batches(dataset, model, source, history, mirrored=True):
            outputs = detector.predict(feature, age, wrong, *heads)
            projected = {arm: native.project(outputs[arm], GRID, "bilinear") for arm in ARMS}
            for i, name in enumerate(batch["sample_id"]):
                case, truth, c_core, core, zones = targets[index]
                ref = trial["frames"][index]
                if ((name, batch["split_group"][i], int(age[i])) != (ref["name"], ref["group"], ref["age"])
                        or (name, ref["group"]) != (case["sample_id"], case["episode"])):
                    raise ValueError("Validation target or history order changed")
                valid = truth != IGNORE_INDEX
                decisions = []
                reference_counts = []
                for arm in ARMS:
                    z = projected[arm][i]
                    measured = native.image_counts(z, truth, c_core)
                    expected = np.asarray(ref["counts"][arm])
                    difference = abs(measured[12] - expected[12])
                    loss_error = max(loss_error, difference)
                    if not np.array_equal(np.delete(measured, 12), np.delete(expected, 12)) or difference > 1e-6:
                        raise ValueError(f"Frozen counts did not reproduce: {seed}/{name}/{arm}")
                    view = z.argmax(0).numpy().astype(np.uint8)
                    view[valid] = z.permute(1, 2, 0)[valid].log_softmax(1).argmax(1).numpy()
                    decisions.append(view)
                    reference_counts.append(expected[:9].reshape(3, 3))
                decisions = np.stack(decisions)
                keys, keep = joint_codes(truth, decisions)
                diagnostics = strata(zones, core, feature[i], projected["original"][i], keep)
                for key, labels in STRATA.items():
                    values[key][s, index] = stratified_joint(keys, diagnostics[key], len(labels))
                joint = values["all"][s, index, 0]
                for arm, expected in zip(ARMS, reference_counts, strict=True):
                    if not np.array_equal(marginal(joint, arm), expected):
                        raise ValueError("Joint transitions failed exact marginal replay")
                if any(not np.array_equal(v[s, index].sum(0), joint) for v in values.values()):
                    raise ValueError("Strata did not partition the frozen labels")
                if name in examples:
                    maps[f"{seed}--{name}"] = decisions
                index += 1
            del projected
        if index != len(targets):
            raise ValueError("Incomplete validation replay")
        losses[str(seed)] = loss_error
        print(f"Seed {seed}: exact integer counts on all {index} frames and {len(ARMS)} arms.", flush=True)
    metadata = {
        "split": "validation", "final_test_used": False, "calibration_images_used": False,
        "identity": identity, "trials": TRIAL_SHA, "classes": list(CLASS_NAMES),
        "seeds": list(e5.SEEDS), "arm_order": list(ARMS), "orientation": "truth followed by arm_order, base 3",
        "strata": STRATA,
        "alignment_and_luma_change_thresholds": {"high_alignment_at_least": .55, "low_luma_change_below": .02},
        "cases": [t[0] for t in targets], "examples": examples,
        "counts_exact": True, "maximum_absolute_native_summed_nll_error_by_seed": losses,
        "previous_frame_age_seconds": {k: history[k]["seconds"] for k in [t[0]["sample_id"] for t in targets]},
        "versions": {"torch": str(torch.__version__), "numpy": str(np.__version__)},
    }
    return metadata, values, maps


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("human", "bulk", "source", "runs", "controls", "assessment", "out"):
        cli.add_argument("--"+key, required=True, type=Path)
    cli.add_argument("--threads", type=int, choices=(1, 2, 3, 4), default=2)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    metadata, values, maps = replay(args.human, args.bulk, args.source, args.runs, args.controls,
                                     args.assessment, args.threads)
    np.savez_compressed(args.out / "counts.npz", **values)
    np.savez_compressed(args.out / "maps.npz", **maps)
    metadata["outputs_sha256"] = {k: sha256_file(args.out / k) for k in ("counts.npz", "maps.npz")}
    metadata["audit_sha256"] = sha256_file(Path(__file__))
    (args.out / "replay.json").write_text(json.dumps(metadata, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
