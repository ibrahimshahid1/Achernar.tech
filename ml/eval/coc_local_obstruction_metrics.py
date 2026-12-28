"""Threshold and episode statistics for the current-image patch experiment."""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from ml.eval.coc_risk import ordered

BINS = 1024
GATES = ("high", "low", "ambiguous", "missing")
DRAWS = 5000


def score_bins(p):
    return np.minimum((BINS * p).astype(np.uint16), BINS - 1)


def histogram(bins, labels):
    keep = labels < 3
    return np.bincount(BINS * labels[keep].astype(int) + bins[keep], minlength=3 * BINS).reshape(3, BINS)


def pixel_cut(negatives):
    keep = int(negatives.sum())
    if not keep:
        raise ValueError("Missing inner calibration visible pixels")
    return int(np.searchsorted(negatives.cumsum(), keep - keep // 20))


def ratio(n, d):
    return float(n / d) if d else None


def auc(positive, negative):
    lower_or_tied = negative.cumsum() - 0.5 * negative
    return ratio(positive @ lower_or_tied, positive.sum() * negative.sum())


def totals(table):
    n = table.sum(axis=1)
    called = table[:, 1]
    tp = called[2]
    return {
        "annotated": n.tolist(),
        "called_obstruction": called.tolist(),
        "call_rate": [ratio(a, b) for a, b in zip(called, n, strict=True)],
        "obstruction_precision": ratio(tp, called.sum()),
        "obstruction_iou": ratio(tp, n[2] + called[:2].sum()),
    }


def paired_delta(grouped, seed=111):
    """Keep both arms and all of an episode's labeled support in each draw."""
    a = np.asarray([value for _, value in sorted(grouped.items())], dtype=np.int64)
    if not len(a):
        return None
    denom = a[:, 1]
    num = a[:, 0]
    n = int(denom.sum())
    if not n:
        return None
    draws = np.random.default_rng(seed).multinomial(len(a), np.full(len(a), 1 / len(a)), size=DRAWS)
    resampled_n = draws @ denom
    resampled_num = draws @ num
    usable = resampled_n > 0
    omitted = denom < n
    delete = (num.sum() - num[omitted]) / (n - denom[omitted])
    return {
        "support": n,
        "episodes": int(np.count_nonzero(denom)),
        "change_pp": 100 * float(num.sum() / n),
        "episode_mean_change_pp": 100 * float(np.mean(num[denom > 0] / denom[denom > 0])),
        "interval_pp": (
            100 * np.quantile(resampled_num[usable] / resampled_n[usable], [0.025, 0.975])
        ).tolist(),
        "leave_one_episode_pp": (
            [100 * float(delete.min()), 100 * float(delete.max())] if delete.size else None
        ),
    }


def ranking(rows, arms):
    """Assign exact per-fold ranking budgets without consulting survey outcomes."""
    budget = {}
    for fold in sorted({r["fold"] for r in rows}):
        present = [r for r in rows if r["fold"] == fold and r["scores"] is not None]
        counts = {
            "top10": len(present) // 10,
            "texture_count": sum(r["prospective"]["texture"] for r in present),
        }
        budget[fold] = dict(available=len(present), **counts)
        for k in arms:
            indices = ordered([r["scores"][k] for r in present], [r["name"] for r in present])
            for place, i in enumerate(indices, 1):
                r = present[i]
                r["rank"][k] = place
                for mode, count in counts.items():
                    r[mode][k] = place <= count
    return budget


def warning_summary(rows, mode, arms):
    group_totals = Counter(r["gate"] for r in rows)
    result = {}
    for method in arms:
        results = {}
        for gate in GATES:
            subset = [r for r in rows if r["gate"] == gate]
            by_episode = defaultdict(list)
            for r in subset:
                by_episode[r["episode"]].append(r[mode][method])
            count = sum(sum(v) for v in by_episode.values())
            results[gate] = {
                "n": group_totals[gate],
                "flagged": count,
                "rate": ratio(count, group_totals[gate]),
                "episodes": len(by_episode),
                "episode_mean_rate": float(np.mean([np.mean(v) for v in by_episode.values()]))
                if by_episode
                else None,
            }
        result[method] = results
    return result


def warning_delta(rows, method, baseline, mode, gates):
    results = {}
    for gate in gates:
        data = defaultdict(lambda: np.zeros(2, np.int64))
        for row in rows:
            if row["gate"] == gate:
                data[row["episode"]] += (int(row[mode][method]) - int(row[mode][baseline]), 1)
        results[gate] = paired_delta(data)
    return results


def pixel_summary(rows, histograms, arms):
    result = {}
    for k in arms:
        obs = [r["pixels"][k] for r in rows if r["pixels"] is not None]
        final = totals(np.sum(obs, axis=0))
        h = histograms[k]
        final["ranking_auc_obstruction_vs_clear"] = auc(h[2], h[0])
        final["ranking_auc_obstruction_vs_cloud"] = auc(h[2], h[1])
        final["ranking_auc_obstruction_vs_all_visible"] = auc(h[2], h[:2].sum(0))
        result[k] = final
    return result


def pixel_delta(rows, method, baseline):
    differences = [defaultdict(lambda: np.zeros(2, np.int64)) for _ in range(3)]
    for row in rows:
        if row["pixels"] is None:
            continue
        for i, (left, right) in enumerate(zip(row["pixels"][method], row["pixels"][baseline], strict=True)):
            if sum(left) != sum(right):
                raise ValueError("Pixel scoring support drift")
            differences[i][row["episode"]] += (left[1] - right[1], sum(left))
    return [paired_delta(g) for g in differences]
