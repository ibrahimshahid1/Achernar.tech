"""Compare E8 cloud fraction on the native human-annotated footprint.

Use the Rust diagnostic's strict >30% predicted contamination rule. Its
model-grid camera region is different from these partial native labels.
Only the hard-label summary arithmetic is shared.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_e8_summary as summary, coc_motion, coc_replay
from ml.train import coc_folds as folds


BASE, CURRENT, TEMPORAL = coc_motion.REFERENCES


def fractions(counts):
    """Input axes: seed, frame, method, (truth × prediction) in row-major order."""
    cm = np.asarray(counts)
    if (cm.ndim != 4 or cm.shape[-1] != 9 or min(cm.shape) == 0 or cm.dtype.kind not in "iu"
            or np.any(cm < 0) or np.any(cm > 512**2)):
        raise ValueError("Invalid native counts")
    cm = cm.astype(np.int64).reshape(*cm.shape[:-1], 3, 3)
    truth = cm.sum(-1)
    if not (truth == truth[:1, :, :1]).all():
        raise ValueError("Annotation denominator changed across predictions")
    if not (cm[..., 2] == cm[:, :, :1, :, 2]).all():
        raise ValueError("Different obstruction decisions")
    visible = truth[0, :, 0, :2].sum(-1)
    total = truth[0, :, 0].sum(-1)
    if not ((total > 0) & (total <= 512**2)).all():
        raise ValueError("Missing or excessive label support")
    predicted = cm.sum(-2)
    exposed = predicted[..., :2].sum(-1)
    reference = summary.ratio(truth[0, :, 0, 1], visible)
    errors = 100.*(summary.ratio(predicted[..., 1], exposed)-reference[None, :, None])
    blocked = 10*predicted[:, :, 0, 2] > 3*total
    annotated = 10*truth[0, :, 0, 2] > 3*total
    return errors, blocked, annotated, visible


def compare(errors, eligible, episodes, names):
    """Aggregate frames within a seed/episode, then represented seeds within each episode."""
    if (len(episodes) != errors.shape[1] or len(names) != errors.shape[2]
            or eligible.shape != errors.shape[:2] or eligible.dtype.kind != "b"
            or not np.isfinite(errors[eligible]).all()):
        raise ValueError("Unpaired or undefined diagnostic")
    if not eligible.any():
        return dict(episodes=0, images=0, cases=0, arms={})
    labels = np.asarray(episodes)
    groups = np.unique(labels[eligible.any(0)])
    by_episode = []
    by_seed = [[] for _ in eligible]
    for label in groups:
        frame_mask = labels == label
        means = []
        for i, use in enumerate(eligible):
            values = errors[i, use & frame_mask]
            if len(values):
                means.append([np.mean(values, axis=0), np.mean(abs(values), axis=0)])
                by_seed[i].append(means[-1][1])
        by_episode.append(np.mean(means, axis=0))
    signed, absolute = np.stack(by_episode).transpose(1, 0, 2)
    ref = names.index(CURRENT)
    changes = absolute-absolute[:, ref, None]
    draws = np.random.default_rng(109).integers(len(groups), size=(10000, len(groups)))
    pooled = abs(errors[eligible])
    arms = {}
    for i, name in enumerate(names):
        delta = changes[:, i]
        severe, previous = pooled[:, i] > 25., pooled[:, ref] > 25.
        interval = (np.quantile(delta[draws].mean(1), [.025, .975]).tolist() if len(groups) > 1 else None)
        arms[name] = dict(mean_abs=float(absolute[:, i].mean()), signed=float(signed[:, i].mean()),
                          p95=float(np.quantile(pooled[:, i], .95)), over25=int(severe.sum()),
                          new=int((severe & ~previous).sum()), resolved=int((~severe & previous).sum()),
                          change=float(delta.mean()), paired_95=interval,
                          wins=int((delta < 0).sum()), losses=int((delta > 0).sum()),
                          by_seed=[float(np.mean([a[i]-a[ref] for a in s])) if s else None for s in by_seed])
    return dict(episodes=len(groups), images=int(eligible.any(0).sum()), cases=int(eligible.sum()), arms=arms)


def report(counts, episodes, names):
    errors, excluded, high, visible = fractions(counts)
    available = np.isfinite(errors).all(-1)
    diagnostic = available & ~excluded
    common = diagnostic & diagnostic.all(0)
    coverage = [[int(((high == label) & (excluded == prediction)).sum()) for prediction in (False, True)]
                for label in (False, True)]
    groups = dict(diagnostic=diagnostic, all_defined=available, all_seeds=common, low_obstruction=diagnostic & ~high)
    return dict(images=len(visible), no_visible_label=int((visible == 0).sum()), obstruction_table=coverage,
                **{k: compare(errors, mask, episodes, names) for k, mask in groups.items()})


def assess(human, source, runs):
    """Require the exact E8 evaluation roster, counts and three motion replay receipts."""
    provenance = coc_replay.source_receipt(coc_motion.__file__, coc_motion.DEPENDENCIES)
    replay = [coc_replay.load_receipt(runs, "motion", seed, provenance) for seed in folds.SEEDS]
    output = dict(runtime_eligible=False, final_test_used=False, seeds=folds.SEEDS,
                  units="percentage points on partially annotated native pixels",
                  obstruction_table="rows truth and columns predicted, each <=30% then >30%, all seed-frame cases",
                  reference=CURRENT, source=sha256_file(Path(__file__)),
                  receipts={seed: sha256_file(runs/"motion"/f"{seed}.json") for seed in folds.SEEDS})
    names = coc_motion.NAMES
    for key in ("cv", "validation"):
        rows, arms, controls, history = summary.collect(human, source, runs, key == "validation")
        frames = [coc_replay.match_frames(r[key], rows, history) for r in replay]
        coc_motion.diagnostics(None, frames, history)
        counts = np.asarray([[summary.verify_counts(x, names) for x in view] for view in frames])
        indices = [arms.index(name) for name in coc_motion.REFERENCES]
        if not np.array_equal(controls[:, :, indices], counts[:, :, :len(indices)]):
            raise ValueError("E8 baseline changed")
        output[key] = report(counts, [x["split_group"] for x in rows], names)
    with (runs/"fractions.json").open("x") as stream:
        json.dump(output, stream, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("human", "source", "runs"):
        cli.add_argument("--"+arg, required=True, type=Path)
    assess(**vars(cli.parse_args()))
