"""Measure how changing the training era affects the value of a prior frame.

Rebuild both training rosters, verify the paired native pixels and models,
and report transfer separately in each direction on the public E8 folds.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_e8 as e8
from ml.eval import coc_e8_summary as stats
from ml.train import coc_era as era
from ml.train import coc_folds as folds
from ml.train import coc_residual as residual

HEADS = (*era.HEADS, *residual.CONTROLS)
ARMS = ("original", *HEADS, *("routed_" + k for k in HEADS))
CURRENT = "routed_weighted_current"
TEMPORAL = "routed_weighted_temporal"
LABELS = ("within", "transfer")


def verify_frame(item, row, previous):
    truth = [row["pixel_counts"][str(i)] for i in range(3)]
    if (
        item["name"] != row["sample_id"]
        or item["group"] != row["split_group"]
        or item["era"] != row["camera_era"]
        or item["age"] != (previous or {}).get("seconds", 0)
        or not 0 <= item["change"] <= 1
    ):
        raise ValueError("Mismatched E9 observation")
    counts = stats.verify_counts(item, ARMS)
    if counts[0].reshape(3, 3).sum(-1).tolist() != truth:
        raise ValueError("Different native support")
    return counts


def collect(human, source, runs):
    if sha256_file(source / "manifest.json") != e8.MANIFEST_SHA:
        raise ValueError("Invalid history")
    history = json.loads((source / "manifest.json").read_bytes())
    rows, plan = folds.roster(human)
    if folds.fingerprint(plan) != e8.PLAN_SHA:
        raise ValueError("Unexpected episode plan")
    expected = {r["sample_id"]: r for r in rows}
    hashes = {}
    changes = {}
    branches = []
    training = []
    for seed in folds.SEEDS:
        by_era = []
        for key in era.ERAS:
            table = {}
            for fold in range(folds.FOLDS):
                split = era.partition(rows, plan, fold, key)
                out = era.folder(runs, split, seed)
                _, _, checkpoint = era.load(out, split, seed)
                fit = json.loads((out / "fit.json").read_bytes())
                result = json.loads((out / "scores.json").read_bytes())
                if (
                    result["checkpoint"] != checkpoint
                    or result["training"] != sha256_file(out / "fit.json")
                    or [item["name"] for item in result["frames"]] != split["evaluation"]
                ):
                    raise ValueError("Invalid era score linkage")
                for name in ("fit.json", "model.pt", "scores.json"):
                    hashes[str((out / name).relative_to(runs))] = sha256_file(out / name)
                training.append(
                    dict(
                        seed=seed,
                        fold=fold,
                        era=key,
                        images=len(split["fit"]),
                        episodes=len(split["groups"]),
                        pixels=fit["counts"],
                        samples=fit["sample_counts"],
                    )
                )
                for item in result["frames"]:
                    name = item["name"]
                    if name in table or changes.setdefault(name, item["change"]) != item["change"]:
                        raise ValueError("Repeated or inconsistent input")
                    table[name] = verify_frame(item, expected[name], history[name])
            if table.keys() != expected.keys():
                raise ValueError("Missing evaluations")
            by_era.append(np.stack([table[k] for k in expected]))
        branches.append(np.stack(by_era))
    return rows, np.stack(branches), hashes, training


def comparisons(grouped, draws=10000):
    """Assess paired levels and a difference of changes with shared resamples.

    Counts have axes seed, episode, training origin, method, confusion cell.
    Each seed and both training origins receive identical episode weights.
    """
    seed = stats.metrics(grouped.sum(axis=1))
    total = stats.metrics(grouped.sum(axis=(0, 1)))
    n = grouped.shape[1]
    weights = np.random.default_rng(17).multinomial(n, np.full(n, 1 / n), size=draws)
    samples = stats.metrics(
        (weights.astype(float) @ grouped.sum(0).reshape(n, -1)).reshape(draws, 2, len(ARMS), 9)
    )

    def estimate(field, terms):
        def apply(values):
            return sum(weight * values[field][..., origin, ARMS.index(arm)] for weight, origin, arm in terms)

        delta = apply(samples)
        valid = delta[np.isfinite(delta)]
        return dict(
            delta=stats.finite(apply(total)),
            by_seed=[stats.finite(x) for x in apply(seed)],
            paired_95=np.quantile(valid, [0.025, 0.975]).tolist() if n >= 2 and len(valid) else None,
            valid_draws=len(valid),
        )

    def contrast(terms):
        return {k: estimate(k, terms) for k in total}

    out = {}
    for i, key in enumerate(LABELS):
        contrasts = [
            (TEMPORAL, CURRENT),
            ("weighted_temporal", "original"),
            ("weighted_temporal", "weighted_current"),
            ("equal_temporal", "weighted_temporal"),
            ("routed_equal_temporal", "routed_equal_current"),
            *((TEMPORAL, "routed_" + c) for c in residual.CONTROLS),
        ]
        out[key] = {a + "-minus-" + b: contrast([(1, i, a), (-1, i, b)]) for a, b in contrasts}
    out["transfer_minus_within"] = {
        a: contrast([(1, 1, a), (-1, 0, a)]) for a in ("original", CURRENT, TEMPORAL, "weighted_temporal")
    }
    out["interaction"] = contrast([(1, 1, TEMPORAL), (-1, 1, CURRENT), (-1, 0, TEMPORAL), (1, 0, CURRENT)])
    return out


def passes(result):
    diff = result["cloud_iou"]
    return (
        all(x is not None and x > 0 for x in diff["by_seed"])
        and diff["paired_95"] is not None
        and diff["paired_95"][0] > 0
        and result["cloud_recall"]["delta"] is not None
        and result["cloud_recall"]["delta"] >= 0
    )


def by_target(rows, counts, key, draws=10000):
    idx = [i for i, r in enumerate(rows) if r["camera_era"] == key]
    origins = [era.ERAS.index(key), 1 - era.ERAS.index(key)]
    aligned = counts[:, origins][:, :, idx].swapaxes(1, 2)
    groups = np.array([rows[i]["split_group"] for i in idx])
    grouped = np.stack([aligned[:, groups == g].sum(1) for g in np.unique(groups)], axis=1)
    contrasts = comparisons(grouped, draws=draws)
    outcomes = {}
    for i, label in enumerate(LABELS):
        totals = grouped[:, :, i].sum(1)
        reference = contrasts[label][TEMPORAL + "-minus-" + CURRENT]
        outcomes[label] = dict(
            fit_era=era.ERAS[origins[i]],
            passes=passes(reference),
            arms={name: stats.arm_summary(totals[:, j]) for j, name in enumerate(ARMS)},
        )
    return dict(
        images=len(groups),
        episodes=grouped.shape[1],
        pixels=grouped[0, :, 0, 0].sum(0).reshape(3, 3).sum(1).tolist(),
        results=outcomes,
        contrasts=contrasts,
    )


def assess(human, source, runs):
    rows, counts, hashes, training = collect(human, source, runs)
    summary = {key: by_target(rows, counts, key) for key in era.ERAS}
    if any(
        summary[key]["episodes"] != n or summary[key]["images"] != m
        for key, n, m in zip(era.ERAS, (106, 31), (496, 149), strict=True)
    ):
        raise ValueError("Incomplete era study")
    era.save(
        runs / "transfer.json",
        dict(
            development_only=True,
            runtime_eligible=False,
            final_test_used=False,
            training=training,
            inputs=hashes,
            source=sha256_file(Path(__file__)),
            stats=sha256_file(Path(stats.__file__)),
            targets=summary,
            bidirectional=all(s["results"]["transfer"]["passes"] for s in summary.values()),
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("human", "source", "runs"):
        cli.add_argument("--" + arg, type=Path, required=True)
    assess(**vars(cli.parse_args()))
