"""Retrospective KHOnet tradeoffs at a fixed decision rule and at matched error counts.

These are descriptive empirical ROC comparisons. No fitted cutoff is returned.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval import coc_kho_metrics as kho, coc_transfer_summary as transfer


def errors(scores, cloudy):
    """FP and FN for every attainable strict cutoff, including both extremes."""
    scores, cloudy = np.asarray(scores), np.asarray(cloudy)
    if (cloudy.dtype != bool or scores.ndim != 1 or scores.shape != cloudy.shape
            or not np.isfinite(scores).all() or not cloudy.any() or cloudy.all()):
        raise ValueError("Expected finite scores for both image classes")
    # Add a tied score level as a whole. The empirical ROC includes no
    # interpolated or label-aware decision inside ties.
    _, rank = np.unique(-scores, return_inverse=True)
    false = np.bincount(rank[~cloudy], minlength=rank.max()+1)
    true = np.bincount(rank[cloudy], minlength=len(false))
    return np.r_[0, false.cumsum()], cloudy.sum() - np.r_[0, true.cumsum()]


def match(scores, cloudy, fp, fn):
    false, misses = errors(scores, cloudy)
    return dict(min_false_cloud_at_most_rgb_misses=int(false[misses <= fn].min()),
                min_misses_at_most_rgb_false_cloud=int(misses[false <= fp].min()))


def fixed_change(values, reference, cloudy, dates, *, draws=1000):
    """Change in mistakes at strict majority, resampling paired whole dates."""
    unique, indices = np.unique(dates, return_inverse=True)
    if len(unique) < 2:
        raise ValueError("Expected multiple dates")
    totals = np.zeros((len(unique), 4))
    old, new = reference > kho.MAJORITY, values > kho.MAJORITY
    np.add.at(totals, indices, np.column_stack((
        ~cloudy, cloudy, (~cloudy & new).astype(int) - (~cloudy & old),
        (cloudy & ~new).astype(int) - (cloudy & ~old))))
    rng = np.random.default_rng(126)
    samples = rng.multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=draws) @ totals
    valid = samples[(samples[:, :2] > 0).all(axis=1)]
    if not len(valid):
        raise ValueError("No two-class draws")

    def rates(a):
        clear, cloud, false, miss = a.T
        return np.stack([false/clear, miss/cloud, (false+miss)/(clear+cloud),
                         .5*(false/clear + miss/cloud)], axis=-1) * 100

    point = rates(totals.sum(0))
    intervals = np.quantile(rates(valid), [.025, .975], axis=0).T
    names = ("false_cloud_rate", "miss_rate", "total_error_rate", "balanced_error_rate")
    delta = totals[:, 2:].sum(1)
    return dict(date_groups=len(unique), valid_draws=len(valid), dates_improved=int((delta < 0).sum()),
                dates_worse=int((delta > 0).sum()), dates_tied=int((delta == 0).sum()),
                changes_pp={name: dict(value=float(p), paired_95=bounds.tolist())
                            for name, p, bounds in zip(names, point, intervals, strict=True)})


def run(folder, out):
    if out.exists():
        raise FileExistsError(out)
    rows, receipts = transfer.load(folder, "khonet")
    common = {}
    for seed, results in rows.items():
        packed = [dict(id=r["id"], label=r["label"], scores=dict(
            original=r["cloud"]["original"]/r["visible"],
            current=r["cloud"]["weighted_current"]/r["visible"],
            bounded=r["cloud"]["bounded"]/r["visible"])) for r in results]
        names, dates, labels, values = kho._validated_arrays(packed)
        if (len(dates) != 13525 or set(labels) != {"ClearNoAurora", "CloudyNoAurora"}
                or not np.isfinite(values).all()):
            raise ValueError("Expected complete fixed aperture")
        ids = sorted((row["id"], row["label"]) for row in packed)
        if common and ids != expected:
            raise ValueError("Changed seed cohort")
        expected, common[seed] = ids, values
    cloudy = labels == "CloudyNoAurora"
    values = dict(zip(names, np.median(list(common.values()), axis=0).T, strict=True))
    rgb = values["original"]
    fp = int((~cloudy & (rgb > kho.MAJORITY)).sum())
    fn = int((cloudy & (rgb <= kho.MAJORITY)).sum())
    matched = {k: match(v, cloudy, fp, fn) for k, v in values.items()}
    fixed = {k: fixed_change(values["bounded"], values[k], cloudy, dates) for k in ("original", "current")}
    write_json(out, dict(receipts=receipts, source=sha256_file(__file__), images=len(dates),
                         original_majority=dict(false_cloud=fp, misses=fn),
                         matched_error_counts=matched, fixed_bounded_minus=fixed,
                         runtime_eligible=False, final_test_used=False,
                         limits="Exploratory on the previously inspected no-aurora images only. "
                         "Current denotes the old weighted correction. The two matched counts are "
                         "separate empirical ROC comparisons. Neither is an operating recommendation."))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(**vars(parser.parse_args()))
