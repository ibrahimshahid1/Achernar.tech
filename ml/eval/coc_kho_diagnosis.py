"""Paired offline diagnosis of single-frame residual transfer on KHOnet."""
from __future__ import annotations

import argparse
from itertools import permutations
import json
from pathlib import Path

import numpy as np
import torch

from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval import coc_external as ext, coc_kho as kho, coc_kho_appearance as appearance
from ml.eval import coc_kho_inputs as cache, coc_kho_intervention as probe, coc_kho_metrics as metrics


FACTORS = ("luminance", "chroma", "spatial")
CURRENT = "weighted_current"


def join(path, names, reference):
    """Disallow exclusions, duplicate frames, missing arms or drift in any reference count."""
    rows = {}
    with path.open() as stream:
        for r in map(json.loads, stream):
            name, n, values = r["id"], r["n"], r["cloud"]
            if (name in rows or name not in reference or type(n) is not int or not 0 < n <= cache.PIXELS
                    or values.keys() != set(probe.ARMS)
                    or any(type(c) is not int or not 0 <= c <= n for c in values.values())):
                raise ValueError("Invalid paired probe row")
            base = reference[name]
            if (n, values["original"], values[CURRENT]) != (
                    base["visible"], base["cloud"]["original"], base["cloud"]["current"]):
                raise ValueError("Failed to match original scores")
            rows[name] = [values[k] / n for k in probe.ARMS]
    if sorted(rows) != names:
        raise ValueError("Incomplete external pairing")
    return np.asarray([rows[k] for k in names])


def read(legacy, previous, inputs, probes, seed, roster, names):
    _, identity = probe.load_heads(legacy, seed)
    ref, prior = cache.reference(previous, seed, roster)
    directory = inputs / str(seed)
    if sorted(probe.read_cache(directory, seed, identity, prior)) != names:
        raise ValueError("Unexpected cached members")
    folder = probes / str(seed)
    receipt = json.loads((folder / "receipt.json").read_text())
    path = folder / "probe.jsonl"
    if (receipt["model"] != identity or prior["model"] != identity or receipt["archive"] != kho.TAR_SHA
            or receipt["inputs"] != probe.input_receipts(inputs, seed)
            or receipt["matched"] != len(names) or receipt["source"] != prior["counts"]
            or receipt["runtime_eligible"] is not False or receipt["code"] != sha256_file(probe.__file__)
            or receipt["counts"] != sha256_file(path)):
        raise ValueError("Unpaired probe or source")
    return join(path, names, ref), receipt


def compare(scores, cloudy, dates=None):
    """Image-level outcomes only. All reported counts use the same strict decision rule."""
    majority = metrics.MAJORITY
    base, old = scores["original"] > majority, scores[CURRENT] > majority
    added = ~cloudy & ~base & old
    reference = metrics._rank_groups(scores[CURRENT], cloudy)
    result = {}
    for key, values in scores.items():
        ranks = metrics._rank_groups(values, cloudy)
        status = values > majority
        entry = metrics._metrics(values, cloudy, ranks)
        entry.update(
            corrected_new_false_positives=int((added & ~status).sum()),
            additional_false_positives_vs_current=int((~cloudy & ~old & status).sum()),
            clear_recovered_vs_current=int((~cloudy & old & ~status).sum()),
            cloudy_recovered_vs_current=int((cloudy & ~old & status).sum()),
            additional_misses_vs_current=int((cloudy & old & ~status).sum()),
        )
        if dates is not None and key in {"original", "equal_current", "weighted_scores",
                                         "cross_weighted_current", "neutral_appearance"}:
            entry["auc_delta_vs_current_by_date"] = metrics._bootstrap(dates, cloudy, reference, ranks)
        result[key] = entry
    return dict(new_false_positives=int(added.sum()), methods=result)


def decompose(scores):
    """Average marginal change in image cloud fraction over all six restoration orders.

    Use the final median score when decomposing the ensemble. No assumption
    that a median commutes with differences or thresholding.
    """
    neutral = scores["neutral_appearance"]
    out = {key: np.zeros_like(neutral, dtype=float) for key in FACTORS}
    orders = list(permutations(FACTORS))
    for order in orders:
        before = neutral
        rest = list(FACTORS)
        for key in order:
            rest.remove(key)
            after = scores["neutral_" + "_".join(rest) if rest else CURRENT]
            out[key] += (after - before) / len(orders)
            before = after
    out["scores_and_bias"] = neutral - scores["original"]
    if not np.allclose(sum(out.values()), scores[CURRENT] - scores["original"], rtol=0, atol=1e-12):
        raise ValueError("Non-closing feature contributions")
    return out


def groups(scores, cloudy):
    base = scores["original"] > metrics.MAJORITY
    old = scores[CURRENT] > metrics.MAJORITY
    return dict(clear=~cloudy, cloudy=cloudy, clear_both_correct=~cloudy & ~base & ~old,
                clear_new_false_positive=~cloudy & ~base & old, clear_already_wrong=~cloudy & base,
                cloudy_new_miss=cloudy & base & ~old, cloudy_new_recovery=cloudy & ~base & old)


def explain(scores, cloudy, dates, x, reference):
    shifts = decompose(scores)
    shifts["total"] = scores[CURRENT] - scores["original"]
    result = {}
    for label, keep in groups(scores, cloudy).items():
        if not keep.any():
            result[label] = dict(images=0)
            continue
        result[label] = dict(images=int(keep.sum()), dates=int(np.unique(dates[keep]).size),
                             aperture_means=appearance.profile(x[keep], reference),
                             mean_cloud_change_pp={k: float(100 * a[keep].mean()) for k, a in shifts.items()},
                             mean_score={k: float(v[keep].mean()) for k, v in scores.items()})
    return result


def by_fit_range(scores, cloudy, dates, x, reference):
    """Source-only marginal ranges. No fitted thresholds, model selection or routing."""
    output = {}
    original = scores["original"]
    old = scores[CURRENT] > metrics.MAJORITY
    for key in ("luma", "red_minus_blue", "texture"):
        j = appearance.FEATURES.index(key)
        low, high = np.percentile(reference[:, j], [5, 95])
        masks = dict(below=x[:, j] < low, middle=(x[:, j] >= low) & (x[:, j] <= high), above=x[:, j] > high)

        def summarize(keep):
            clear = keep & ~cloudy & (original <= metrics.MAJORITY)
            cloud = keep & cloudy & (original > metrics.MAJORITY)
            return dict(images=int(keep.sum()), dates=int(np.unique(dates[keep]).size),
                        original_true_negative=int(clear.sum()), new_overcall=int((clear & old).sum()),
                        original_true_positive=int(cloud.sum()), new_miss=int((cloud & ~old).sum()))

        # Within broad bins of the original cloud score, does transfer still vary with appearance?
        output[key] = dict(q05=float(low), q95=float(high), ranges={
            name: dict(all=summarize(keep), by_original_fraction=[
                summarize(keep & (original > lo if lo else original >= 0) & (original <= hi))
                for lo, hi in zip((0., .1, .2, .3, .4), (.1, .2, .3, .4, .5), strict=True)
            ]) for name, keep in masks.items()
        })
    return output


def by_arm(values):
    return dict(zip(probe.ARMS, values.T, strict=True))


@torch.inference_mode()
def run(archive, legacy, previous, inputs, probes, fit, out):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    roster = kho.roster(archive)
    names = sorted(k for k, r in roster.items() if r["class_in_tar"] in {"ClearNoAurora", "CloudyNoAurora"})
    dates = np.asarray([metrics.FILENAME.fullmatch(k).group(1)[:8] for k in names])
    cloudy = np.asarray([roster[k]["class_in_tar"] == "CloudyNoAurora" for k in names])
    if len(names) != cache.N or cloudy.sum() != 9827:
        raise ValueError("Invalid whole-image cohort")
    receipts, seeds = {}, {}
    for seed in ext.TRIALS:
        seeds[seed], receipts[seed] = read(legacy, previous, inputs, probes, seed, roster, names)
    values = by_arm(np.median(np.stack(list(seeds.values())), axis=0))
    training, reference = appearance.fitting(fit, legacy, min(ext.TRIALS))
    x = appearance.khonet(inputs / str(min(ext.TRIALS)), names)
    training["aperture_means"] = appearance.profile(reference)
    write_json(out, dict(
        final_test_used=False, runtime_eligible=False, diagnostics_only=True,
        archive=kho.TAR_SHA, index=kho.INDEX_SHA, primary_radius=ext.PRIMARY, receipts=receipts,
        sources={Path(p).name: sha256_file(p) for p in
                 (__file__, probe.__file__, cache.__file__, appearance.__file__, metrics.__file__)},
        cohort=dict(clear=int((~cloudy).sum()), cloudy=int(cloudy.sum()), dates=int(np.unique(dates).size)),
        ensemble=compare(values, cloudy, dates), training=training,
        by_seed={k: compare(by_arm(v), cloudy) for k, v in seeds.items()},
        fit_range=by_fit_range(values, cloudy, dates, x, reference),
        groups=explain(values, cloudy, dates, x, reference),
        majority_strictly_above=metrics.MAJORITY,
        interpretation=[
            "Exploratory after IBR-123. Labels are whole images. No cloud-fraction or obstruction truth.",
            "Means use the full 48 px disk including possibly blocked areas. Predictions use RGB visibility.",
            "The appearance comparison uses all paired fitting frames, including partly labeled ones.",
            "The baseline term scores_and_bias retains original logits and neutralizes appearance in the head.",
            "Restore brightness and neighborhood mean, RGB differences, and spatial detail and RMS in all orders.",
            "These interventions may be off the natural image manifold and cannot establish a physical cause.",
            "Date intervals are descriptive, paired, unadjusted and may share weather across dates.",
        ]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "legacy", "previous", "inputs", "probes", "fit", "out"):
        cli.add_argument("--"+key, required=True, type=Path)
    run(**vars(cli.parse_args()))
