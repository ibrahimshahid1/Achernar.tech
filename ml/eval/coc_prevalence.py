"""Check whether image-only obstruction area can select a score offset.

Retrospective E8 diagnostic. Only camera support and RGB logits enter the
selector. Human labels score the resulting predictions on their native grid.
"""
from __future__ import annotations

from functools import partial

import numpy as np
import torch

from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_e8_summary as summary, coc_geometry_audit as geometry, coc_replay, coc_weights
from ml.train import coc_temporal as e7


MASKS_SHA = "173f1ffabb91963b81d45405346534b53207aaba00a09d24d72f3437e4e504ef"
REFERENCE = ("original", "weighted_temporal", "routed_weighted_temporal")
ALTERNATIVES = ("shifted_mask", "present_area", "paired_area", "paired_preserve")
NAMES = REFERENCE + ALTERNATIVES
DEPENDENCIES = (("weights", coc_weights.__file__), ("geometry", geometry.__file__))


def load_masks(path):
    if sha256_file(path) != MASKS_SHA:
        raise ValueError("Unverified producer geometry")
    with np.load(path, allow_pickle=False) as archive:
        return {k: torch.from_numpy(geometry.content_zones(archive[k]) > 0) for k in archive.files}


def coverage(current, prior, active, fit_counts):
    """Count the original RGB model's blocked pixels on the whole camera support."""
    if (active.dtype != torch.bool or active.shape != (e7.SIZE, e7.SIZE) or not active.any()
            or not all(x.shape == (3, *active.shape) and torch.isfinite(x).all() for x in (current, prior))
            or len(fit_counts) != 3 or not all(type(n) is int and n > 0 for n in fit_counts)):
        raise ValueError("Invalid area inputs")

    def blocked(scores):
        return int(((scores.argmax(0) == 2) & active).sum())

    return dict(current=blocked(current), prior=blocked(prior), support=int(active.sum()),
                fit_blocked=fit_counts[2], fit_total=sum(fit_counts))


def routes(area):
    """Use a strict integer comparison to the fold's fitting-label frequency."""
    if area is None:
        return dict.fromkeys(ALTERNATIVES, "original")
    if (not all(type(x) is int for x in area.values())
            or not 0 < area["fit_blocked"] < area["fit_total"]
            or not 0 < area["support"] <= e7.SIZE**2
            or any(not 0 <= area[k] <= area["support"] for k in ("current", "prior"))):
        raise ValueError("Invalid area evidence")
    threshold = area["support"] * area["fit_blocked"]
    present = area["current"] * area["fit_total"] > threshold
    both = present and area["prior"] * area["fit_total"] > threshold
    return dict(shifted_mask="shifted_mask",
                present_area="weighted_temporal" if present else "shifted_mask",
                paired_area="weighted_temporal" if both else "shifted_mask",
                paired_preserve="weighted_temporal" if both else "routed_weighted_temporal")


def shifted_labels(temporal, log_weights):
    """Vary obstruction only. Preserve the unadjusted sky/cloud comparison."""
    if (temporal.ndim != 2 or temporal.shape[1] != 3 or log_weights.shape != (3,)
            or not torch.isfinite(temporal).all() or not torch.isfinite(log_weights).all()):
        raise ValueError("Invalid temporal scores")
    blocked = (temporal - log_weights).argmax(1) == 2
    return torch.where(blocked, 2, temporal[:, :2].argmax(1))


@torch.no_grad()
def replay(data, human, source, history, model, folder, seed, fold, checkpoint, *, masks):
    report, heads = coc_replay.load_controls(folder, seed, fold, checkpoint, ["weighted_temporal"])
    log_weights = coc_weights.log_class_weights(report["fit_counts"])
    frames = []
    for _, features, ages, targets in coc_replay.native_batches(data, human, source, history, model,
                                                               report["frames"]):
        scores = coc_replay.control_scores(features, ages, heads)
        for i, (record, row, keep, truth) in enumerate(targets):
            pair = history[record["sample_id"]]
            area = None
            if pair:
                area = coverage(scores["original"][i], features[i, e7.CURRENT:e7.CURRENT+3],
                                masks[pair["mask_id"]], report["fit_counts"])
            selected = routes(area)
            counts = {k: row["counts"][k] for k in REFERENCE}
            base = coc_replay.native_scores(scores["original"], i, keep)
            raw = coc_replay.native_scores(scores["weighted_temporal"], i, keep)
            blocked = coc_replay.checked_counts(base, truth, counts["original"])
            coc_replay.checked_counts(raw, truth, counts["weighted_temporal"])
            coc_replay.checked_counts(raw, truth, counts["routed_weighted_temporal"], blocked)
            labels = shifted_labels(raw, log_weights)
            counts["shifted_mask"] = np.bincount(3*truth + labels.numpy(), minlength=9).tolist()
            counts.update({key: counts[arm] for key, arm in selected.items()})
            result = dict(row, counts=counts, area=area)
            summary.verify_counts(result, NAMES)
            frames.append(result)
    return frames


def study(human, source, database, controls, runs, seed):
    masks = load_masks(database.parent/"geometry_masks.npz")
    coc_replay.run_trial(human, source, database, controls, runs, seed, name="prevalence",
                         study_file=__file__, replay=partial(replay, masks=masks), dependencies=DEPENDENCIES)


def diagnostics(_report, frames, history):
    included = []
    for view in frames:
        counts = dict(eligible=0, current_above=0, both_above=0)
        for row in view:
            area = row["area"]
            if (area is None) != (history[row["name"]] is None):
                raise ValueError("Changed eligibility")
            choices = routes(area)
            if any(row["counts"][key] != row["counts"][arm] for key, arm in choices.items()):
                raise ValueError("Classification differs from recorded rule")
            counts["eligible"] += int(area is not None)
            counts["current_above"] += int(choices["present_area"] == "weighted_temporal")
            counts["both_above"] += int(choices["paired_area"] == "weighted_temporal")
        included.append(counts)
    return dict(by_seed_coverage=included, geometry_sha256=MASKS_SHA)


def assess(human, source, runs):
    pairs = [(k, ref) for k in ALTERNATIVES for ref in (*REFERENCE[1:], "shifted_mask") if k != ref]
    coc_replay.assess(human, source, runs, name="prevalence", study_file=__file__, references=REFERENCE,
                      names=NAMES, pairs=pairs, diagnostics=diagnostics, dependencies=DEPENDENCIES)


if __name__ == "__main__":
    coc_replay.cli(__doc__, study, assess)
