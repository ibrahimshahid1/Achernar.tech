"""E8 post-hoc obstruction decisions, independent of the temporal cloud decision.

Uses the frozen E8 heads. No fitting, threshold search or deployment. Replay
verifies the original hard decisions at every development target before saving.
"""
from __future__ import annotations

import numpy as np
import torch

from ml.eval import coc_e8_summary as summary, coc_replay
from ml.train import coc_temporal as e7


REFERENCE = ("original", "weighted_current", "weighted_temporal", "equal_temporal",
             "routed_weighted_temporal")
ALTERNATIVES = ("equal_mask", "smoothed_mask", "unanimous", "corroborated")
NAMES = REFERENCE + ALTERNATIVES


def decide(current, previous, temporal, equal, smoothed, age):
    """Native logits at N locations. Every returned mask uses the same sky decision."""
    if (current.ndim != 2 or current.shape[1] != 3
            or not all(x.shape == current.shape and torch.isfinite(x).all()
                       for x in (current, previous, temporal, equal, smoothed))):
        raise ValueError("Expected matching finite native logits")
    base = current.argmax(1)
    if not 0 < age <= e7.MAX_AGE:
        return dict.fromkeys(ALTERNATIVES, base)
    original = base == 2
    prior = previous.argmax(1) == 2
    a = temporal.argmax(1) == 2
    b = equal.argmax(1) == 2
    sky = temporal[:, :2].argmax(1)
    agree = a == b
    masks = {"equal_mask": b, "smoothed_mask": smoothed.argmax(1) == 2,
             "unanimous": torch.where(agree, a, original),
             "corroborated": torch.where(agree & (a == prior), a, original)}
    return {k: torch.where(mask, 2, sky) for k, mask in masks.items()}


@torch.no_grad()
def replay(data, human, source, history, model, folder, seed, fold, checkpoint):
    report, heads = coc_replay.load_controls(folder, seed, fold, checkpoint, REFERENCE[1:4])
    frames = []
    for _, x, age, targets in coc_replay.native_batches(data, human, source, history, model, report["frames"]):
        z = coc_replay.control_scores(x, age, heads)
        z["previous"] = x[:, e7.CURRENT:e7.CURRENT+3]
        z["smoothed"] = .75*z["original"] + .25*z["previous"]
        for i, (_, row, keep, truth) in enumerate(targets):
            at = {k: coc_replay.native_scores(v, i, keep) for k, v in z.items()}
            counts = {k: row["counts"][k] for k in REFERENCE}
            for name in REFERENCE[:4]:
                coc_replay.checked_counts(at[name], truth, counts[name])
            frozen = at["original"].argmax(1).numpy() == 2
            coc_replay.checked_counts(at["weighted_temporal"], truth, counts[REFERENCE[-1]], frozen)
            preds = decide(at["original"], at["previous"], at["weighted_temporal"], at["equal_temporal"],
                           at["smoothed"], row["age"])
            counts.update({k: np.bincount(3*truth + p.numpy(), minlength=9).tolist() for k, p in preds.items()})
            result = dict(row, counts=counts)
            summary.verify_counts(result, NAMES)
            frames.append(result)
    return frames


def study(human, source, database, controls, runs, seed):
    coc_replay.run_trial(human, source, database, controls, runs, seed,
                         name="obstruction", study_file=__file__, replay=replay)


def diagnostics(report, _frames, _history):
    primary = report["comparisons"]["corroborated-minus-original"]
    iou = primary["contamination_iou"]
    signal = (all(x is not None and x > 0 for x in iou["by_seed"])
              and iou["paired_95"] is not None and iou["paired_95"][0] > 0
              and primary["cloud_recall"]["delta"] >= 0)
    return {"positive_signal": signal}


def assess(human, source, runs):
    pairs = [(k, parent) for k in ALTERNATIVES for parent in ("weighted_temporal", "equal_temporal")]
    coc_replay.assess(human, source, runs, name="obstruction", study_file=__file__,
                      references=REFERENCE, names=NAMES, pairs=pairs, diagnostics=diagnostics)


if __name__ == "__main__":
    coc_replay.cli(__doc__, study, assess)
