"""Frozen E8 loss-weight sensitivity on development folds and reused validation."""

from __future__ import annotations

import torch

from ml.eval import coc_e8 as e8, coc_e8_summary as summary, coc_replay
from ml.train import coc_temporal as e7


REFERENCE = ("original", "weighted_current", "weighted_temporal", "equal_current", "equal_temporal")
ALTERNATIVES = ("remove_current", "remove_temporal", "add_current", "add_temporal")
NAMES = REFERENCE + ALTERNATIVES


def log_class_weights(counts):
    """Return the finite three-class log weights used by inverse-root weighting."""
    if (not isinstance(counts, (list, tuple)) or len(counts) != 3
            or any(type(value) not in (int, float) for value in counts)):
        raise ValueError("Expected three finite positive fitting class counts")
    try:
        values = torch.tensor(counts, dtype=torch.float32)
    except (OverflowError, RuntimeError) as exc:
        raise ValueError("Expected three finite positive fitting class counts") from exc
    if not ((values > 0) & torch.isfinite(values)).all():
        raise ValueError("Expected three finite positive fitting class counts")
    weights = values.rsqrt().log()
    if not torch.isfinite(weights).all():
        raise ValueError("Nonfinite fitting log weights")
    return weights


def offset_counts(scores, truth, log_weights, age, original_counts):
    """Probe score offsets without changing the unavailable-history fallback."""
    if not 0 < age <= e7.MAX_AGE:
        return dict.fromkeys(ALTERNATIVES, original_counts)
    counts = {}
    for kind in ("current", "temporal"):
        counts["remove_"+kind] = e8.classify(scores["weighted_"+kind] - log_weights, truth)[0]
        counts["add_"+kind] = e8.classify(scores["equal_"+kind] + log_weights, truth)[0]
    return counts


@torch.no_grad()
def replay(data, human, source, history, model, folder, seed, fold, checkpoint):
    report, heads = coc_replay.load_controls(folder, seed, fold, checkpoint, REFERENCE[1:])
    log_weights = log_class_weights(report["fit_counts"])
    frames = []
    for _, x, age, targets in coc_replay.native_batches(data, human, source, history, model, report["frames"]):
        z = coc_replay.control_scores(x, age, heads)
        for i, (_, row, keep, truth) in enumerate(targets):
            at = {k: coc_replay.native_scores(v, i, keep) for k, v in z.items()}
            counts = {k: row["counts"][k] for k in REFERENCE}
            for name in REFERENCE:
                coc_replay.checked_counts(at[name], truth, counts[name])
            counts.update(offset_counts(at, truth, log_weights, row["age"], counts["original"]))
            result = dict(row, counts=counts)
            summary.verify_counts(result, NAMES)
            frames.append(result)
    return frames


def study(human, source, database, controls, runs, seed):
    coc_replay.run_trial(human, source, database, controls, runs, seed,
                         name="weights", study_file=__file__, replay=replay)


def assess(human, source, runs):
    pairs = [(direction+"_"+kind, ref+"_"+kind) for direction in ("remove", "add")
             for ref in ("weighted", "equal") for kind in ("temporal", "current")]
    coc_replay.assess(human, source, runs, name="weights", study_file=__file__,
                      references=REFERENCE, names=NAMES, pairs=pairs)


if __name__ == "__main__":
    coc_replay.cli(__doc__, study, assess)
