"""Summarize paired development episodes and external filename dates."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval import coc_kho_metrics as kho
from ml.eval.coc_transfer_correction import ARMS, BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, FLAGS, fraction, sources
from ml.train import coc_folds


def absolute_error_bounds(reference, prediction):
    """Extrema over the complete interval compatible with the partial mask."""
    lo, hi = reference
    closest = float(np.clip(prediction, lo, hi))
    return abs(prediction - closest), max(abs(prediction - lo), abs(prediction - hi))


def paired_error_bounds(reference, original, candidate):
    """Both arms share the same unknown true fraction in every image."""
    lo, hi = reference
    knots = [lo, hi, np.clip(original, lo, hi), np.clip(candidate, lo, hi)]
    deltas = [abs(candidate - truth) - abs(original - truth) for truth in knots]
    return min(deltas), max(deltas)


def episode_estimate(items):
    """Use matched images within episodes and resample entire episodes."""
    if not items:
        return dict(images=0, episodes=0, mean=None, interval=None)
    episodes, idx = np.unique([group for group, _ in items], return_inverse=True)
    data = np.asarray([value for _, value in items])
    by_episode = np.bincount(idx, weights=data) / np.bincount(idx)
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(
        len(episodes), size=(BOOTSTRAP_DRAWS, len(episodes)))
    return dict(images=len(data), episodes=len(episodes), mean=float(np.mean(by_episode)),
                interval=np.percentile(by_episode[draws].mean(axis=1), [2.5, 97.5]).tolist())


def score_arm(row, method):
    """The matched annotation region and the full grid answer different questions."""
    c = row["methods"][method]
    matched, vis = row["matched"], row["visible"]
    true_sky = sum(row["counts"][:2])
    matched_error = None
    if matched:
        matched_error = abs(c["matched_cloud"] - row["matched_truth_cloud"]) / matched
    return dict(accuracy=fraction(c["correct"], true_sky), matched_error=matched_error,
                full_fraction=fraction(c["cloud"], vis))


def per_method(rows):
    """Pooled counts and image-average masked error for one seed or fold."""
    return {
        k: dict(
            confusion=np.sum([r["methods"][k]["confusion"] for r in rows], axis=0).reshape(3, 3).tolist(),
            matched_mae=mean_defined([score_arm(r, k)["matched_error"] for r in rows]),
        )
        for k in ARMS
    }


def mean_defined(values):
    present = [value for value in values if value is not None]
    return float(np.mean(present)) if present else None


def dev_slice(rows):
    method = per_method(rows)
    count = len(rows)
    for entry in method.values():
        confusion = np.array(entry["confusion"])
        entry["visible_accuracy"] = fraction(int(confusion[0, 0] + confusion[1, 1]),
                                             int(confusion[:2].sum()))
    return dict(
        images=count, episodes=len({r["group"] for r in rows}),
        labeled=sum(sum(r["counts"]) for r in rows), truth_visible=sum(sum(r["counts"][:2]) for r in rows),
        rgb_visible=sum(r["visible"] for r in rows), matched=sum(r["matched"] for r in rows),
        matched_images=sum(r["matched"] > 0 for r in rows), unknown=sum(r["unannotated"] for r in rows),
        adjustment_active=sum(r["active_visible"] for r in rows), changed=sum(r["changed"] for r in rows),
        recovered=sum(r["recovered"] for r in rows), harmed=sum(r["harmed"] for r in rows),
        results=method,
    )


def development(by_seed):
    by_name = {}
    for seed, rows in by_seed.items():
        if len(rows) != 645 or len({r["name"] for r in rows}) != len(rows):
            raise ValueError(f"Incomplete seed {seed} development roster")
        for r in rows:
            by_name.setdefault(r["name"], []).append(r)
    if len(by_name) != 645:
        raise ValueError("Development views differ by seed")

    pairs = {k: [] for k in ("accuracy", "matched_error", "weighted_current_accuracy", "weighted_current_matched_error")}
    bounds, paired = {key: [] for key in ARMS}, []
    image_match_wins = dict(wins=0, losses=0, ties=0)
    for rows in by_name.values():
        if len(rows) != len(by_seed) or any(
            (r["group"], r["fold"], r["counts"], r["size"], r["bounds"]) !=
            (rows[0]["group"], rows[0]["fold"], rows[0]["counts"], rows[0]["size"], rows[0]["bounds"])
            for r in rows
        ):
            raise ValueError("Development truth or fold changed across seeds")
        group = rows[0]["group"]
        scores = {k: [score_arm(r, k) for r in rows] for k in ARMS}
        for comparator in ("original", "weighted_current"):
            for quantity in ("accuracy", "matched_error"):
                diffs = [
                    new[quantity] - old[quantity]
                    for new, old in zip(scores["bounded"], scores[comparator], strict=True)
                    if new[quantity] is not None and old[quantity] is not None
                ]
                if diffs:
                    key = quantity if comparator == "original" else f"{comparator}_{quantity}"
                    diff = float(np.mean(diffs))
                    pairs[key].append((group, diff))
                    if key == "matched_error":
                        image_match_wins["wins" if diff < -1e-12 else "losses" if diff > 1e-12 else "ties"] += 1

        # Compare median full-grid hard fractions on the same frames. A frame
        # with no known sky is excluded because a completion could have no sky.
        reference = rows[0]["bounds"]
        if reference is not None and sum(rows[0]["counts"][:2]) and all(r["visible"] for r in rows):
            predictions = {k: float(np.median([s["full_fraction"] for s in v])) for k, v in scores.items()}
            for k, p in predictions.items():
                bounds[k].append(absolute_error_bounds(reference, p))
            paired.append(paired_error_bounds(reference, predictions["original"], predictions["bounded"]))

    return dict(
        pooled=dev_slice([r for rows in by_seed.values() for r in rows]),
        by_seed={seed: dict(**dev_slice(rows), folds={
            fold: dev_slice([r for r in rows if r["fold"] == fold]) for fold in range(coc_folds.FOLDS)
        }) for seed, rows in by_seed.items()},
        paired_delta_by_episode={k: episode_estimate(v) for k, v in pairs.items()},
        annotated_fraction_image_wins=image_match_wins,
        full_grid_fraction=dict(
            images=len(paired), mae_bounds={key: np.mean(value, axis=0).tolist() if value else None
                                           for key, value in bounds.items()},
            bounded_minus_original_mae_bounds=np.mean(paired, axis=0).tolist() if paired else None,
        ),
    )


def khonet_comparison(names, labels, scores, bootstrap):
    dates = np.asarray([kho.FILENAME.fullmatch(name).group(1)[:8] for name in names])
    cloudy = np.asarray(labels) == "CloudyNoAurora"
    if (len(names) != 13525 or cloudy.sum() != 9827
            or set(labels) != {"ClearNoAurora", "CloudyNoAurora"} or scores.keys() != set(ARMS)):
        raise ValueError("Unrecognized external class labels")
    ranks = {k: kho._rank_groups(v, cloudy) for k, v in scores.items()}
    metrics = {k: kho._metrics(v, cloudy, ranks[k]) for k, v in scores.items()}
    result = {}
    new = scores["bounded"] > kho.MAJORITY
    for k in ("original", "weighted_current"):
        ref = scores[k] > kho.MAJORITY
        result[k] = dict(
            clear_recovered=int((~cloudy & ref & ~new).sum()),
            additional_false_cloud=int((~cloudy & ~ref & new).sum()),
            cloudy_recovered=int((cloudy & ~ref & new).sum()),
            additional_cloud_misses=int((cloudy & ref & ~new).sum()),
        )
        if bootstrap:
            result[k]["auc_delta_by_date"] = kho._bootstrap(dates, cloudy, ranks[k], ranks["bounded"])
    originally_clear = scores["original"] <= kho.MAJORITY
    old_extra = ~cloudy & originally_clear & (scores["weighted_current"] > kho.MAJORITY)
    return dict(images=len(names), dates=len(set(dates)), clear=int((~cloudy).sum()),
                cloudy=int(cloudy.sum()), methods=metrics, bounded_comparison=result,
                old_extra_false_cloud=int(old_extra.sum()),
                old_extra_false_cloud_recovered=int((old_extra & ~new).sum()))


def khonet(by_seed):
    names = sorted(row["id"] for row in by_seed[min(by_seed)])
    if len(names) != len(set(names)):
        raise ValueError("Duplicate external image")
    labels = None
    by_seed_scores, summaries = {}, {}
    for seed, rows in by_seed.items():
        rows = sorted(rows, key=lambda row: row["id"])
        if [r["id"] for r in rows] != names:
            raise ValueError("External rows differ by seed")
        seen_labels = [r["label"] for r in rows]
        if labels is not None and labels != seen_labels:
            raise ValueError("External truth differs by seed")
        labels = seen_labels
        by_seed_scores[seed] = {k: np.asarray([r["cloud"][k] / r["visible"] for r in rows]) for k in ARMS}
        summaries[seed] = khonet_comparison(names, labels, by_seed_scores[seed], bootstrap=False)
        summaries[seed]["visible_pixels"] = sum(r["visible"] for r in rows)
        summaries[seed]["adjusted_pixels"] = sum(r["active_visible"] for r in rows)
        summaries[seed]["switched_pixels"] = sum(r["changed"] for r in rows)
    ensemble = {k: np.median([view[k] for view in by_seed_scores.values()], axis=0) for k in ARMS}
    return dict(ensemble=khonet_comparison(names, labels, ensemble, bootstrap=True), by_seed=summaries)


def load(out, part):
    if part not in {"khonet", "development"}:
        raise ValueError("Unrecognized transfer sample")
    all_rows, checksums = {}, {}
    expected = sources()
    for seed in coc_folds.SEEDS:
        trial = out / str(seed) / f"{part}.json"
        counts = trial.with_suffix(".jsonl")
        report = json.loads(trial.read_bytes())
        trained = trial.with_name("development.json")
        study = json.loads(trained.read_bytes())
        if (report["seed"] != seed or study["seed"] != seed
                or study["sources"] != expected or study["split"] != coc_folds.SPLIT_SHA
                or report["counts"] != sha256_file(counts)
                or study["counts"] != sha256_file(trained.with_suffix(".jsonl"))
                or any(record[k] != v for record in (report, study) for k, v in FLAGS.items())):
            raise ValueError("Invalid experiment output")
        if part == "khonet" and report["fit"] != sha256_file(trained):
            raise ValueError("External counts are unpaired with the intended fit")
        all_rows[seed] = [json.loads(line) for line in counts.read_bytes().splitlines()]
        checksums[seed] = sha256_file(trial)
    return all_rows, checksums


def summarize(run, out):
    if out.exists():
        raise FileExistsError(out)
    dev, dev_files = load(run, "development")
    transfer, transfer_files = load(run, "khonet")
    write_json(out, dict(
        development=development(dev), khonet=khonet(transfer), receipts=dict(development=dev_files,
                                                                              khonet=transfer_files),
        interpretation=[
            "Development pixel counts pool repeated predictions from three seeds. Episode intervals average "
            "available seed differences within images before resampling whole episodes.",
            "The matched annotated fraction uses only labeled sky that RGB marks visible. "
            "The full-grid bounds use median fractions across seeds under one common unknown truth.",
            "Full-grid error bounds relax each compatible discrete fraction set to its interval. "
            "They are conditional on the frozen human annotation labels.",
            "KHOnet labels apply to whole images. The primary aperture is diagnostic and the cohort had "
            "already been inspected in IBR-123 and IBR-124.",
            "Date intervals are descriptive paired bootstrap intervals. Weather may persist across dates.",
        ],
        source=sha256_file(__file__), **FLAGS,
    ))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    summarize(**vars(cli.parse_args()))
