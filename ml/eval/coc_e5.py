"""E5 public-only comparison of COC input detail and network width.

Score one trial at a time with --trial, or omit it to evaluate the full grid
and compare all arms. Per-trial reports are reusable for in-memory analysis
with summarize(). See ml/coc/README.md for the frozen design.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from ml.coc import CLASS_NAMES, IGNORE_INDEX
from ml.coc.calibration_split import calibration_split
from ml.coc.checkpoint import load_checkpoint
from ml.coc.data import HumanCloudDataset, inspect_human_dataset
from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_native as native
from ml.eval.coc_e1 import RECORDS, SEEDS
from ml.eval.coc_e2 import CAMERA_ERAS, CHECKPOINTS, _read_case
from ml.eval.coc_e3 import NLL
from ml.eval.coc_e4 import E4_TRAINER_SHA, SPLIT_SHA, TARGETS, _check_fit
from ml.models.cloud_classifier import variant_config

# Control names match the archived E4 trial directories. All comparisons
# use raw logits, including those from the E4 controls.
ARMS = {"cosine": ("tiny", 128), "tiny192": ("tiny", 192), "small128": ("small", 128),
        "tiny224": ("tiny", 224), "fixed": ("tiny", 128)}
FIT_PIXELS = {128: [964009, 1206749, 195580], 192: [2167304, 2713076, 439653],
              224: [2955062, 3698379, 599208]}
NATIVE_PIXELS = [2957312, 4282653, 582008]
E5_TRAINER_SHA = "a6bdbd2ce3dd2c14deb4f7447f57da6fb147db60d91d2d4a4579264153260d06"
TRAINER = "ml/train/train_cloud_segmentation.py"


@dataclass
class Inputs:
    human: Path
    split: dict
    identity: dict
    targets: list
    episodes: dict

    @classmethod
    def load(cls, human):
        split = calibration_split(human)
        digest = hashlib.sha256((json.dumps(split, sort_keys=True, indent=2) + "\n").encode()).hexdigest()
        if digest != SPLIT_SHA or split["records_sha256"] != RECORDS:
            raise ValueError("Expected the frozen E4 public split")
        identity = inspect_human_dataset(human, verify_splits={"train", "validation"})
        validation = HumanCloudDataset(human, "validation", 512)
        targets, episodes = [], {}
        counts = np.zeros(3, dtype=np.int64)
        for row in validation.records:
            name, era = row["split_group"], row["camera_era"]
            if episodes.setdefault(name, era) != era:
                raise ValueError("Camera era changes within an episode")
            with Image.open(human / row["mask"]) as f:
                mask = np.array(f)
            if mask.shape != (512, 512) or not np.isin(mask, [0, 1, 2, IGNORE_INDEX]).all():
                raise ValueError("Expected native public labels")
            counts += np.bincount(mask[mask != IGNORE_INDEX], minlength=3)
            targets.append((row["sample_id"], name, mask, native.interior(mask)))
        if (len(targets) != 150 or len(episodes) != 28 or set(episodes.values()) != CAMERA_ERAS
                or not set(TARGETS) <= episodes.keys() or counts.tolist() != NATIVE_PIXELS):
            raise ValueError("Validation population changed")
        return cls(human, split, identity, targets, dict(sorted(episodes.items())))


def cost(model, size):
    """Count Conv2d multiply-accumulates from actual tensors for one RGB image."""
    counts, hooks = [], []

    def count(layer, _, output):
        counts.append(output.numel() * layer.weight[0].numel())

    try:
        for mod in model.modules():
            if isinstance(mod, torch.nn.Conv2d):
                hooks.append(mod.register_forward_hook(count))
        with torch.inference_mode():
            model(torch.zeros(1, 3, size, size))
    finally:
        for hook in hooks:
            hook.remove()
    return {"conv_macs": sum(counts), "parameters": sum(p.numel() for p in model.parameters())}


def lowpass(rgb128, size):
    """Re-expand the same PIL 128px RGB the control saw, with no label change."""
    pixels = np.rint(rgb128.transpose(1, 2, 0) * 255).astype(np.uint8)
    image = Image.fromarray(pixels).resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0


@torch.inference_mode()
def score(model, data, inputs, *, recorded=None, nearest=False):
    """Replay model-grid counts exactly, then score shared native coordinates."""
    modes = ("bilinear", "nearest-exact") if nearest else ("bilinear",)
    results = {mode: {name: np.zeros(native.FIELDS) for name in inputs.episodes} for mode in modes}
    raw = {name: np.zeros((3, 3), dtype=np.int64) for name in inputs.episodes}
    loss = 0.
    for start, batch in enumerate(DataLoader(data, batch_size=16, shuffle=False)):
        logits = model(batch["image"])
        if not torch.isfinite(logits).all():
            raise ValueError("Invalid logits")
        idx = start * 16
        targets = inputs.targets[idx:idx + len(logits)]
        for i, (sample, episode, _, _) in enumerate(targets):
            if sample != batch["sample_id"][i] or episode != batch["split_group"][i]:
                raise ValueError("Validation inputs and native masks out of order")
            if recorded is not None:
                y = batch["mask"][i]
                keep = y != IGNORE_INDEX
                z = logits[i].permute(1, 2, 0)[keep]
                truth = y[keep].long()
                raw[episode] += torch.bincount(3 * truth + z.argmax(1), minlength=9).reshape(3, 3).numpy()
                loss += torch.nn.functional.cross_entropy(z.double(), truth, reduction="sum").item()
        for mode in modes:
            projected = native.project(logits, (512, 512), mode)
            for value, (_, episode, mask, inside) in zip(projected, targets, strict=True):
                results[mode][episode] += native.image_counts(value, mask, inside)
            del projected
    if recorded is not None:
        if (set(recorded["by_episode"]) != raw.keys()
                or any(not np.array_equal(matrix, recorded["by_episode"][name]["confusion_matrix"])
                       for name, matrix in raw.items())
                or not np.isclose(loss / sum(v.sum() for v in raw.values()), recorded[NLL], atol=1e-6, rtol=0)):
            raise ValueError("Model-grid replay differs from its training receipt")
    return {mode: [stats[k].tolist() for k in inputs.episodes] for mode, stats in results.items()}


def verify(inputs, path, arm, seed):
    variant, size = ARMS[arm]
    schedule = "fixed" if arm == "fixed" else "cosine"
    run, quality, history, receipt = _read_case(path, seed, False, "uniform", schedule=schedule,
                                                 variant=variant, size=size)
    _check_fit(run, history, path, inputs.split, inputs.identity, schedule, fit_counts=FIT_PIXELS[size])
    source = receipt["source_evidence"]["computation_sha256"]
    control = arm in ("fixed", "cosine")
    expected = {E4_TRAINER_SHA, E5_TRAINER_SHA} if control else {E5_TRAINER_SHA}
    paired = run["config"].get("pair_tiny_augmentation", False)
    if (run["architecture"] != variant_config(variant) or source[TRAINER] not in expected
            or type(paired) is not bool or paired == control):
        raise ValueError("Unexpected architecture, training source or augmentation stream")
    return quality, receipt


def trial(inputs, path, arm, seed):
    quality, receipt = verify(inputs, path, arm, seed)
    variant, size = ARMS[arm]
    data = HumanCloudDataset(inputs.human, "validation", size, cache=True)
    result = {"arm": arm, "seed": seed, "variant": variant, "size": size, "artifact": receipt,
              "episodes": inputs.episodes, "scores": {}, "evaluation_source_sha256": {
                  name: sha256_file(Path(__file__).with_name(name))
                  for name in ("coc_native.py", "coc_e5.py", "coc_e4.py", "coc_e2.py", "coc_e1.py")}}
    for cp, file in (("selected", "best.pt"), ("last", "last.pt")):
        model, _ = load_checkpoint(path / file)
        scores = score(model, data, inputs, recorded=quality[CHECKPOINTS[cp]], nearest=cp == "last")
        result["scores"][cp] = scores["bilinear"]
        if cp == "last":
            result["cost"] = cost(model, size)
            result["scores"]["nearest"] = scores["nearest-exact"]
            if size > 128:
                blurred = HumanCloudDataset(inputs.human, "validation", 128, cache=True)
                for item in blurred.cache:
                    item["image"] = lowpass(item["image"], size)
                result["scores"]["lowpass"] = score(model, blurred, inputs)["bilinear"]
    return result


def strata(episodes):
    names = list(episodes)
    return {"all": list(range(len(names))),
            **{era: [i for i, k in enumerate(names) if episodes[k] == era] for era in sorted(CAMERA_ERAS)},
            **{name: [names.index(name)] for name in TARGETS}}


def summarize(trials):
    """Summarize only complete paired rosters. Never average per-image IoU."""
    expected = {f"{arm}-{seed}" for arm in ARMS for seed in SEEDS}
    if set(trials) != expected:
        raise ValueError("Incomplete E5 comparison")
    reference = trials["cosine-17"]
    episodes = reference["episodes"]
    groups = strata(episodes)
    signature = None
    for name, t in trials.items():
        if (name != f"{t['arm']}-{t['seed']}" or list(episodes.items()) != list(t["episodes"].items())
                or (t["variant"], t["size"]) != ARMS[t["arm"]]
                or t["evaluation_source_sha256"] != reference["evaluation_source_sha256"]):
            raise ValueError("Trial identity, episodes or evaluator changed")
        evidence = t["artifact"]["source_evidence"]
        # The single intentional E4/E5 trainer difference was checked in verify().
        sig = ({k: v for k, v in evidence["computation_sha256"].items() if k != TRAINER},
               evidence["versions"])
        if signature is not None and sig != signature:
            raise ValueError("Unexpected source or training environment change")
        signature = sig

    def rows(arm, method):
        values = np.array([trials[f"{arm}-{s}"]["scores"][method] for s in SEEDS])
        if (values.shape != (len(SEEDS), len(episodes), native.FIELDS)
                or not (values[..., :9].reshape(len(SEEDS), len(episodes), 3, 3).sum((1, 3))
                        == NATIVE_PIXELS).all()):
            raise ValueError("Unexpected number of labeled validation pixels")
        return values

    def summarize_pair(a, b):
        return {key: native.compare(a[:, idx], b[:, idx]) for key, idx in groups.items()}

    methods = {}
    for method in ("last", "selected", "nearest"):
        data = {k: rows(k, method) for k in ARMS}
        results = {k: {group: native.describe(v[:, idx].sum((0, 1))) for group, idx in groups.items()}
                   for k, v in data.items()}
        pairs = [("cosine", arm) for arm in ARMS if arm != "cosine"]
        pairs.extend([("tiny192", "small128"), ("tiny224", "small128")])
        methods[method] = {
            "arms": results,
            "contrasts": {f"{b}-minus-{a}": summarize_pair(data[a], data[b]) for a, b in pairs},
        }
    detail = {}
    for arm in ("tiny192", "tiny224"):
        a, b = rows(arm, "lowpass"), rows(arm, "last")
        detail[arm] = {"lowpass": native.describe(a.sum((0, 1))), "native_minus_lowpass": summarize_pair(a, b)}
    return {"design": "IBR-86 E5", "primary": "last", "sensitivity": ["nearest", "selected"],
            "metric": "Contamination IoU on identical labeled 512px coordinates. Pooled across seeds.",
            "counts": "Each label contributes once per seed. Episode intervals condition on fitted models.",
            "bootstrap": {"seed": 17, "draws": 10000, "unit": "paired validation episode"},
            "records_sha256": RECORDS, "split_sha256": SPLIT_SHA, "class_order": CLASS_NAMES,
            "native_pixels_per_seed": NATIVE_PIXELS, "trial_grid": list(ARMS),
            "methods": methods, "detail": detail, "trials": trials, "runtime_eligible": False,
            "final_test_used": False, "local_target_domain_qualified": False}


def evaluate(human, e4, runs, single=None):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    inputs = Inputs.load(human)
    results = {}
    for arm in ARMS:
        for seed in SEEDS:
            name = f"{arm}-{seed}"
            if single and name != single:
                continue
            root = e4 if arm in ("fixed", "cosine") else runs
            results[name] = trial(inputs, root / name, arm, seed)
    return results[single] if single else summarize(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--human-root", type=Path, required=True)
    parser.add_argument("--e4-root", type=Path, required=True)
    parser.add_argument("--trial", choices=[f"{a}-{s}" for a in ARMS for s in SEEDS])
    parser.add_argument("runs", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.human_root, args.e4_root, args.runs, args.trial),
                     allow_nan=False, indent=2))
