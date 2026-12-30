"""Probability reliability on the held-out RGB-visible, annotated sky intersection."""
from __future__ import annotations

from collections import Counter
import numpy as np

from ml.eval.coc_calibration_replay import ARMS, BINS

MEASURES = ("nll", "brier", "incorrect", "confident", "confident_errors")


def proportions(stats):
    """All input rows here have at least one labeled visible pixel."""
    n = stats["pixels"]
    table = np.asarray(stats["bins"], dtype=float)
    if (n <= 0 or table.shape != (3, BINS) or not np.isfinite(table).all() or np.min(table) < 0
            or table[0].sum() != n or (table[1:] > table[0]).any()
            or table[2].sum() != stats["cloudy"]
            or not 0 <= stats["confident_errors"] <= stats["confident"] <= n):
        raise ValueError("Corrupt reliability bins")
    return np.asarray([stats[k] for k in MEASURES] + table.flatten().tolist()) / n


def describe(vector):
    summary = dict(zip(MEASURES, vector[:len(MEASURES)].tolist(), strict=True))
    weight, score, truth = vector[len(MEASURES):].reshape(3, BINS)
    if not np.isclose(weight.sum(), 1):
        raise ValueError("Bin weights do not sum to one")
    summary["ece"] = float(abs(score-truth).sum())
    summary["probability_bias"] = float(score.sum()-truth.sum())
    summary["error_among_confident"] = (
        summary["confident_errors"]/summary["confident"] if summary["confident"] else None)
    summary["reliability"] = [dict(mass=float(n), mean_p=float(p/n) if n else None,
                                   observed=float(y/n) if n else None)
                              for n, p, y in zip(weight, score, truth, strict=True)]
    return summary


def aggregate(rows, *, draws=2000):
    """Average seeds per image, then images per episode. Resample paired episodes."""
    data, groups, totals, support = [], [], [], 0
    for row in rows:
        vectors = []
        for record in row["members"]:
            stats = [record["arms"][method]["stats"] for method in ARMS]
            if len({(s["pixels"], s["cloudy"]) for s in stats}) != 1:
                raise ValueError("Arms scored different labels")
            if not stats[0]["pixels"]:
                continue
            n = stats[0]["pixels"]
            x = np.stack([proportions(s) for s in stats])
            vectors.append(x)
            totals.append(n*x)
            support += n
        if vectors:
            data.append(np.mean(vectors, axis=0))
            groups.append(row["episode"])
    if not data:
        return dict(images=0)
    names, idx, counts = np.unique(groups, return_inverse=True, return_counts=True)
    means = np.zeros((len(names), *data[0].shape))
    np.add.at(means, idx, data)
    means /= counts[:, None, None]
    equal = means.mean(0)
    pooled = np.sum(totals, axis=0) / support
    result = dict(images=len(data), episodes=len(names), seed_images=len(totals), seed_pixels=support,
                  equal_episode={name: describe(v) for name, v in zip(ARMS, equal, strict=True)},
                  pooled={name: describe(v) for name, v in zip(ARMS, pooled, strict=True)})
    if draws and len(names) >= 2:
        n = len(names)
        weights = np.random.default_rng(127).multinomial(n, np.full(n, 1/n), size=draws) / n
        changes = {}
        for arm in ("temperature", "affine"):
            for comparator in ("bounded", "weighted_current"):
                d = means[:, ARMS.index(arm), :3] - means[:, ARMS.index(comparator), :3]
                lows, highs = np.quantile(weights @ d, [.025, .975], axis=0)
                changes[arm+"_minus_"+comparator] = {
                    k: dict(delta=float(value), paired_95=[float(lo), float(hi)])
                    for k, value, lo, hi in zip(MEASURES[:3], d.mean(0), lows, highs, strict=True)}
        result["equal_episode_changes"] = changes
    return result


def slices(rows):
    """Brightness strata are score-blind descriptions of the registered camera images."""
    available = [r for r in rows if r["brightness"] is not None]
    lo, hi = np.quantile([r["brightness"] for r in available], [1/3, 2/3])
    masks = dict(dimmer=[r for r in available if r["brightness"] <= lo],
                 middle=[r for r in available if lo < r["brightness"] <= hi],
                 brighter=[r for r in available if hi < r["brightness"]])
    masks.update({"era_"+str(k): [r for r in rows if r["era"] == k] for k in Counter(r["era"] for r in rows)})
    masks.update(fallback=[r for r in rows if r["original_history"] != "paired"],
                 paired=[r for r in rows if r["original_history"] == "paired"])
    result = {}
    for name, items in masks.items():
        part = aggregate(items, draws=0)
        means = part.get("equal_episode", {})
        for arm in means.values():
            del arm["reliability"]
        result[name] = dict(images=len(items), scored=part["images"], metrics=means)
    return dict(brightness_tertiles=[float(lo), float(hi)], strata=result)
