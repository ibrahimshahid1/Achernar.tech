"""Native E6 joint, observability and visible-state evaluation on public validation.

Run against a frozen E5 assessment, E4 tiny controls and completed E6 trials.
No model or threshold selection occurs here.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ml.coc import IGNORE_INDEX
from ml.coc.checkpoint import load_checkpoint
from ml.coc.data import HumanCloudDataset
from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_e5 as e5, coc_native as native
from ml.eval.coc_episode_audit import DATES
from ml.eval.coc_episode_replay import RECEIPTS
from ml.models.cloud_classifier import CloudSegmenter
from ml.train import coc_visibility as experiment

# Additional sufficient statistics beyond native.FIELDS:
# 2x2 observability and state confusions (truth rows), then log loss sums.
EXTRA = 10


def decompose(scores, mask):
    """Score obstruction on all labels. Score sky vs cloud only on visible truth."""
    if scores.shape != (3, *mask.shape) or not np.isin(mask, [0, 1, 2, IGNORE_INDEX]).all():
        raise ValueError("Unexpected labels or dimensions")
    valid = mask != IGNORE_INDEX
    y = torch.from_numpy(mask[valid].astype(np.int64))
    z = scores.permute(1, 2, 0)[torch.from_numpy(valid)].double()
    if not torch.isfinite(z).all():
        raise ValueError("Nonfinite score")
    obscured = y == 2
    visible = ~obscured
    # Log-odds of contamination against *both* visible classes together.
    b = z[:, 2] - torch.logsumexp(z[:, :2], 1)
    obstruction = torch.bincount(2 * obscured.long() + (b >= 0).long(), minlength=4)
    binary_nll = torch.nn.functional.softplus(torch.where(obscured, -b, b)).sum()
    state = z[visible, :2]
    labels = y[visible]
    state_cm = torch.bincount(2 * labels + state.argmax(1), minlength=4)
    state_nll = torch.nn.functional.cross_entropy(state, labels, reduction="sum")
    return np.r_[obstruction.numpy(), state_cm.numpy(), binary_nll.item(), state_nll.item()]


def task_metrics(counts):
    a, b, c, d, sky, into_cloud, into_sky, cloud, obs_loss, state_loss = counts[native.FIELDS:]
    def ratio(x, y):
        return float(x / y) if y else None

    if a + b != sky + into_cloud + into_sky + cloud:
        raise ValueError("State support changed")
    if not np.isclose(obs_loss + state_loss, counts[12], rtol=1e-6, atol=1e-6):
        raise ValueError("Joint and separate log losses disagree")
    return dict(obstruction_iou=ratio(d, b+c+d), obstruction_recall=ratio(d, c+d),
                false_obstruction_rate=ratio(b, a+b), obstruction_nll=ratio(obs_loss, a+b+c+d),
                conditional_state_nll=ratio(state_loss, a+b),
                conditional_cloud_recall=ratio(cloud, cloud+into_sky),
                conditional_sky_recall=ratio(sky, sky+into_cloud),
                conditional_accuracy=ratio(sky+cloud, a+b))


@torch.inference_mode()
def score(inputs, data, model, factorized):
    totals = {k: np.zeros(native.FIELDS + EXTRA) for k in inputs.episodes}
    frames = []
    for batch in DataLoader(data, batch_size=16):
        raw = native.project(model(batch["image"]), (512, 512), "bilinear")
        scores = experiment.joint_log_probs(raw) if factorized else raw
        for i, z in enumerate(scores):
            name, group, mask, inside = inputs.targets[len(frames)]
            if name != batch["sample_id"][i] or group != batch["split_group"][i]:
                raise ValueError("Input order changed")
            counts = np.r_[native.image_counts(z, mask, inside), decompose(z, mask)]
            task_metrics(counts)
            totals[group] += counts
            frames.append(dict(name=name, group=group, counts=counts.tolist()))
    if len(frames) != len(inputs.targets):
        raise ValueError("Incomplete replay")
    return np.stack(list(totals.values())), frames


def load_trial(path, seed, arm, control):
    meta = json.loads((path / "trial.json").read_text())
    artifact = path / "research.pt"
    if (meta["arm"] != arm or meta["seed"] != seed or meta["control"] != control
            or meta["split"] != e5.SPLIT_SHA or meta["fit_pixels"] != e5.FIT_PIXELS[128]
            or meta["trainer_sha256"] != sha256_file(Path(experiment.__file__))
            or meta["artifact"] != sha256_file(artifact) or meta["runtime_eligible"] is not False
            or meta["final_test_used"] is not False
            or [r["epoch"] for r in meta["history"]] != list(range(1, 13))
            or meta["history"][-1]["next_rate"] != 0):
        raise ValueError("E6 provenance mismatch")
    saved = torch.load(artifact, map_location="cpu", weights_only=True)
    if (saved["arm"], saved["seed"]) != (arm, seed):
        raise ValueError("Wrong E6 trial")
    torch.manual_seed(seed)
    model = CloudSegmenter(variant="tiny")
    if experiment.model_hash(model) != meta["initial"]:
        raise ValueError("Wrong initialization")
    model.load_state_dict(saved["research_e6"], strict=True)
    if experiment.model_hash(model) != meta["final"]:
        raise ValueError("Wrong E6 parameters")
    return model.eval(), meta


def mean_seed_iou_change(before, after, draws=10000):
    """Resample the same episodes across all seeds, averaging per-seed IoU differences."""
    counts = np.random.default_rng(17).multinomial(before.shape[1],
                                                   np.full(before.shape[1], 1/before.shape[1]), size=draws)
    def iou(x):
        cm = x[..., :9].reshape(*x.shape[:2], 3, 3)
        hit = cm[..., 2, 2]
        union = cm[..., 2, :].sum(-1) + cm[..., :, 2].sum(-1) - hit
        n, d = counts @ hit.T, counts @ union.T
        return np.divide(n, d, out=np.full_like(n, np.nan, dtype=float), where=d > 0)
    delta = (iou(after) - iou(before)).mean(1)
    valid = delta[np.isfinite(delta)]
    return dict(draws=draws, valid=len(valid),
                paired_95=np.quantile(valid, [.025, .975]).tolist() if len(valid) else None)


def summarize(before, after):
    # Validate the support of each episode in both arms using the existing E5 contract.
    compare = native.compare(before[..., :native.FIELDS], after[..., :native.FIELDS])
    def describe(x):
        return {**native.describe(x[:native.FIELDS]), **task_metrics(x)}
    def arm(series):
        return dict(pooled=describe(series.sum((0, 1))), by_seed=[describe(x.sum(0)) for x in series])
    delta = compare["delta_by_seed"]["contamination_iou"]
    bootstrap = mean_seed_iou_change(before, after)
    bootstrap["mean_delta"] = float(np.mean(delta)) if all(x is not None for x in delta) else None
    return dict(joint=arm(before), factorized=arm(after), pooled_comparison=compare,
                mean_seed_iou=bootstrap)


def evaluate(human, controls, assessment, trials):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    inputs = e5.Inputs.load(human)
    if sha256_file(assessment) != RECEIPTS["assessment"]:
        raise ValueError("Unrecognized E5 reference")
    reference = json.loads(assessment.read_text())["trials"]
    data = HumanCloudDataset(human, "validation", 128, cache=True)
    groups = list(inputs.episodes)
    selected = np.array([g.split(":")[1] in DATES for g in groups])
    if int(selected.sum()) != 4:
        raise ValueError("Unexpected episode selection")
    raw, before, after = {}, [], []
    for seed in e5.SEEDS:
        name = f"cosine-{seed}"
        target = reference[name]
        source = controls / name
        _, receipt = e5.verify(inputs, source, "cosine", seed)
        digest = receipt["checkpoints"]["last"]["sha256"]
        if (digest != target["artifact"]["checkpoints"]["last"]["sha256"]
                or list(target["episodes"]) != groups):
            raise ValueError("Unexpected control")
        model, _ = load_checkpoint(source / "last.pt")
        candidate, meta = load_trial(trials / f"factorized-{seed}", seed, "factorized", digest)
        if seed == 17:
            replay, control_meta = load_trial(trials / "joint-17", seed, "joint", digest)
            if (experiment.model_hash(replay) != experiment.model_hash(model)
                    or [r["draws_sha256"] for r in meta["history"]]
                    != [r["draws_sha256"] for r in control_meta["history"]]):
                raise ValueError("Control parameters or paired draws changed")
        base, records = score(inputs, data, model, False)
        if not np.allclose(base[:, :native.FIELDS], target["scores"]["last"], atol=1e-6, rtol=0):
            raise ValueError("Control differs from E5 native episode scores")
        trial, tests = score(inputs, data, candidate, True)
        raw[str(seed)] = dict(control=digest, candidate=meta["artifact"], joint=records, factorized=tests)
        before.append(base)
        after.append(trial)
        print("Replayed", seed, flush=True)
    before, after = np.stack(before), np.stack(after)
    return dict(episodes=groups, trials=raw, assessment_sha256=RECEIPTS["assessment"],
                source_sha256=sha256_file(Path(__file__)), final_test_used=False, runtime_eligible=False,
                validation=summarize(before, after),
                four=summarize(before[:, selected], after[:, selected]),
                others=summarize(before[:, ~selected], after[:, ~selected]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("human", "controls", "assessment", "trials", "out"):
        p.add_argument("--" + arg, type=Path, required=True)
    args = vars(p.parse_args())
    out = args.pop("out")
    body = json.dumps(evaluate(**args), indent=2, allow_nan=False)
    with out.open("x") as f:
        f.write(body + "\n")
