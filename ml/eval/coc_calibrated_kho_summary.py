"""Aggregate hard decisions and confidence diagnostics for the frozen transfer."""
from __future__ import annotations

import json

import numpy as np

from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_kho_metrics as kho

BOOTSTRAP_SEED = 127
BOOTSTRAP_DRAWS = 1000
CONTRASTS = (
    ("weighted_current", "original"), ("bounded", "original"), ("bounded", "weighted_current"),
    ("temperature", "bounded"), ("affine", "bounded"), ("affine", "original"),
    ("affine", "weighted_current"),
)


def by_class(values, cloudy, reducer):
    return {name: reducer(values[mask]) for name, mask in (("clear", ~cloudy), ("cloudy", cloudy))}


def hard_metrics(scores, cloudy):
    ranks = kho._rank_groups(scores, cloudy)
    result = kho._metrics(scores, cloudy, ranks)
    clear_groups, cloudy_groups, n_levels = ranks
    # These cross-class score ties receive one-half weight in AUC.
    cross_ties = np.bincount(clear_groups, minlength=n_levels) @ np.bincount(
        cloudy_groups, minlength=n_levels)
    fp, fn = (result["confusion"][key] for key in ("fp", "fn"))
    return dict(**result, errors=fp + fn, exact_half_images=by_class(scores == .5, cloudy,
                                                                     lambda v: int(v.sum())),
                cross_class_score_ties=int(cross_ties))


def errors_on_flag(scores, cloudy, flag):
    cloud = scores > .5
    return dict(images=int(flag.sum()), clear=int((flag & ~cloudy).sum()),
                cloudy=int((flag & cloudy).sum()), false_cloud=int((flag & ~cloudy & cloud).sum()),
                cloud_miss=int((flag & cloudy & ~cloud).sum()))


def diagnostic(scores, cloudy, flags):
    result = {}
    for arm, values in scores.items():
        result[arm] = dict(
            flagged=errors_on_flag(values, cloudy, flags[arm]),
            unflagged=errors_on_flag(values, cloudy, ~flags[arm]),
            flagged_by_bounded=errors_on_flag(values, cloudy, flags["bounded"]),
            unflagged_by_bounded=errors_on_flag(values, cloudy, ~flags["bounded"]),
        )
    return result


def transitions(arm, base, cloudy):
    old, new = base > .5, arm > .5
    return dict(
        clear_recovered=int((~cloudy & old & ~new).sum()),
        additional_false_cloud=int((~cloudy & ~old & new).sum()),
        cloudy_recovered=int((cloudy & ~old & new).sum()),
        additional_cloud_misses=int((cloudy & old & ~new).sum()),
    )


def auc_by_draw(weights, ranks, cloudy):
    return np.array([kho._auc(ranks, seen[~cloudy], seen[cloudy]) for seen in weights])


def paired_bootstrap(scores, cloudy, dates, *, draws=BOOTSTRAP_DRAWS):
    """Use matched resamples of filename dates for each method and metric."""
    unique, indices = np.unique(dates, return_inverse=True)
    n_dates = len(unique)
    if n_dates < 2 or min(np.unique(indices[cloudy]).size, np.unique(indices[~cloudy]).size) < 2:
        raise ValueError("Expected multiple dates representing each image class")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    date_weights = np.array([np.bincount(rng.integers(n_dates, size=n_dates), minlength=n_dates)
                             for _ in range(draws)])
    counts = np.column_stack((np.bincount(indices[~cloudy], minlength=n_dates),
                              np.bincount(indices[cloudy], minlength=n_dates)))
    per_class = date_weights @ counts
    valid = (per_class > 0).all(axis=1)
    if not valid.any():
        raise ValueError("No paired bootstrap sample retained both image classes")
    date_weights, per_class = date_weights[valid], per_class[valid]
    weights = date_weights[:, indices]
    ranks = {arm: kho._rank_groups(values, cloudy) for arm, values in scores.items()}
    auc_samples = {arm: auc_by_draw(weights, rank, cloudy) for arm, rank in ranks.items()}
    aucs = {arm: kho._auc(rank) for arm, rank in ranks.items()}
    error_totals = {}
    for arm, values in scores.items():
        pred = values > .5
        fp = np.bincount(indices[~cloudy & pred], minlength=n_dates)
        fn = np.bincount(indices[cloudy & ~pred], minlength=n_dates)
        error_totals[arm] = np.column_stack((fp, fn))

    def error_rates(error, n):
        fp, fn = error.T
        clear, cloud = n.T
        fr, mr = fp / clear, fn / cloud
        return np.stack((fr, mr, (fp + fn) / (clear + cloud), (fr + mr) / 2), axis=-1) * 100

    result = {}
    labels = ("false_cloud_rate", "cloud_miss_rate", "total_error_rate", "balanced_error_rate")
    for new, ref in CONTRASTS:
        date_errors = error_totals[new] - error_totals[ref]
        point = error_rates(date_errors.sum(0), counts.sum(0))
        intervals = np.quantile(error_rates(date_weights @ date_errors, per_class), [.025, .975], axis=0).T
        day_changes = date_errors.sum(1)
        result[f"{new}_minus_{ref}"] = dict(
            auc=dict(delta=float(aucs[new] - aucs[ref]),
                     paired_95=np.quantile(auc_samples[new] - auc_samples[ref], [.025, .975]).tolist()),
            error_rate_delta_pp={k: dict(delta=float(p), paired_95=ci.tolist())
                                 for k, p, ci in zip(labels, point, intervals, strict=True)},
            dates_improved=int((day_changes < 0).sum()), dates_worse=int((day_changes > 0).sum()),
            dates_tied=int((day_changes == 0).sum()),
            flips=transitions(scores[new], scores[ref], cloudy),
        )
    return dict(seed=BOOTSTRAP_SEED, draws=draws, valid_draws=int(valid.sum()),
                dates=n_dates, contrasts=result)


def describe(scores, cloudy, dates, flags, probability):
    return dict(
        hard={arm: hard_metrics(values, cloudy) for arm, values in scores.items()},
        paired_by_date=paired_bootstrap(scores, cloudy, dates),
        low_margin_diagnostics=diagnostic(scores, cloudy, flags),
        visible_pixel_mean_probability_by_image={arm: dict(
            class_mean=by_class(p, cloudy, lambda v: float(v.mean())),
            class_median=by_class(p, cloudy, lambda v: float(np.median(v))),
        ) for arm, p in probability.items()},
    )


def pixel_totals(rows, arms):
    return dict(
        visible_pixels=sum(row["visible"] for row in rows),
        adjusted_pixels_bounded=sum(row["active_visible"] for row in rows),
        changed_rgb_to_bounded=sum(row["changed"] for row in rows),
        zero_log_odds={arm: sum(row["zero"][arm] for row in rows) for arm in arms},
        low_margin_count={arm: sum(row["low"][arm] for row in rows) for arm in arms},
        affine_pixel_transitions={key: sum(row["affine_pixel_transitions"][key] for row in rows)
                                  for key in rows[0]["affine_pixel_transitions"]},
    )


def summarize(folder, provenance, arms, margin):
    labels, ids, dates = None, None, None
    summaries, views = {}, {}
    for seed, receipt in provenance["seeds"].items():
        path = folder / f"{seed}.jsonl"
        if sha256_file(path) != receipt["counts"]:
            raise ValueError("Transfer counts did not verify")
        with path.open() as stream:
            rows = sorted(map(json.loads, stream), key=lambda row: row["id"])
        row_ids = [row["id"] for row in rows]
        row_labels = [row["label"] for row in rows]
        if len(set(row_ids)) != len(row_ids) or len(row_ids) != provenance["images"]:
            raise ValueError("Wrong KHOnet cohort")
        if ids is None:
            ids, labels = row_ids, row_labels
            dates = np.array([kho.FILENAME.fullmatch(name).group(1)[:8] for name in ids])
        elif row_ids != ids or row_labels != labels:
            raise ValueError("Different KHOnet images or labels by seed")
        cloudy = np.array(labels) == "CloudyNoAurora"
        if cloudy.sum() != 9827 or (~cloudy).sum() != 3698 or set(labels) != {"ClearNoAurora", "CloudyNoAurora"}:
            raise ValueError("Wrong KHOnet no-aurora class counts")
        n = np.array([row["visible"] for row in rows])
        cloud = {arm: np.array([row["cloud"][arm] for row in rows]) for arm in arms}
        low = {arm: np.array([row["low"][arm] for row in rows]) for arm in arms}
        probability = {arm: np.array([row["probability"][arm] for row in rows]) for arm in arms}
        if (not np.array_equal(cloud["temperature"], cloud["bounded"])
                or (n <= 0).any() or (n > provenance["support"]).any()):
            raise ValueError("Temperature hard counts or RGB visible pixels changed")
        scores = {arm: cloud[arm] / n for arm in arms}
        flags = {arm: low[arm] * 4 > n for arm in arms}
        views[seed] = (scores, flags, probability)
        summaries[seed] = dict(**describe(scores, cloudy, dates, flags, probability),
                               pixels=pixel_totals(rows, arms))

    ensemble_scores, ensemble_flags, ensemble_probability, variation = {}, {}, {}, {}
    for arm in arms:
        seed_scores = np.stack([v[0][arm] for v in views.values()])
        seed_votes = (seed_scores > .5).sum(0)
        seed_flags = np.stack([v[1][arm] for v in views.values()]).sum(0)
        ensemble_scores[arm] = np.median(seed_scores, axis=0)
        ensemble_flags[arm] = seed_flags >= 2
        ensemble_probability[arm] = np.median([v[2][arm] for v in views.values()], axis=0)
        variation[arm] = dict(
            cloudy_vote_histogram=np.bincount(seed_votes, minlength=4).tolist(),
            low_margin_flag_histogram=np.bincount(seed_flags, minlength=4).tolist(),
            seed_auc=[v["hard"][arm]["auc"] for v in summaries.values()],
            seed_errors=[v["hard"][arm]["errors"] for v in summaries.values()],
        )
    ensemble = describe(ensemble_scores, cloudy, dates, ensemble_flags, ensemble_probability)
    return dict(
        provenance=provenance, by_seed=summaries, ensemble=ensemble, seed_variation=variation,
        cohort=dict(images=len(ids), clear=int((~cloudy).sum()), cloudy=int(cloudy.sum()),
                    dates=len(set(dates))),
        rules=dict(
            cloudy_pixel_log_odds_strictly_above=0,
            cloudy_image_fraction_strictly_above=.5,
            low_margin_absolute_log_odds_strictly_below=float(margin),
            diagnostic_image_flag_fraction_strictly_above=.25,
            thresholds_selected_on_khonet=False,
            aggregator="Per-image median over seeds; flag if at least two seed flags.",
            probability="Within-image mean of sigmoid(log-odds) on RGB-visible pixels. The image class "
                        "describes the whole photograph. These descriptive means carry no pixel calibration claim.",
            intervals="Paired 95% percentile intervals over filename dates. Observing conditions can "
                      "persist across dates. The cohort was already inspected in earlier diagnostics.",
        ),
    )
