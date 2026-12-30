"""Check what a fitting cadence encodes and intervene only on time out of episode."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median

import torch

from ml.coc import IGNORE_INDEX
from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval import coc_e8, coc_replay, coc_risk_inputs, coc_sky_report as sky
from ml.eval import coc_trex as trex, coc_trex_timing as timing
from ml.train import coc_folds as folds, coc_residual, coc_temporal as temporal


def stratum(seconds):
    if 301 <= seconds <= 353:
        return "short"
    if 1146 <= seconds <= 1211:
        return "long"
    return "isolated" if seconds else "missing"


def fraction(rows):
    clear = sum(row["clear"] for row in rows)
    cloudy = sum(row["cloudy"] for row in rows)
    return cloudy / (cloudy+clear) if cloudy+clear else None


def describe(rows):
    """The source clock has no verified time zone. Only compare recorded hours."""
    groups = defaultdict(lambda: defaultdict(list))
    summary = {}
    for mode in ("short", "long", "isolated", "missing"):
        selected = [r for r in rows if stratum(r["age"]) == mode]
        for row in selected:
            groups[row["group"]][mode].append(row)
        summary[mode] = dict(images=len(selected), episodes=len({r["group"] for r in selected}),
                             by_hour=dict(Counter(r["hour"] for r in selected)),
                             central_luma=timing.describe([r["luma"] for r in selected]),
                             fit_pixels=[sum(r[k] for r in selected) for k in ("clear", "cloudy", "blocked")],
                             cloud_share_of_sampled_sky=fraction(selected))
    paired = []
    for modes in groups.values():
        short, long = fraction(modes["short"]), fraction(modes["long"])
        if short is not None and long is not None:
            paired.append(100 * (long - short))
    summary["within_episode_long_minus_short_pp"] = dict(
        stats=timing.describe(paired), positive=sum(x > 0 for x in paired), negative=sum(x < 0 for x in paired))
    return summary


def sample(fit, registered):
    rows, _ = folds.roster(fit)
    names = [r["sample_id"] for r in rows]
    draw = coc_residual.selection(names)
    data = folds.dataset(fit, names)
    result = []
    for i, name in enumerate(names):
        age, group, status = registered[name]
        item = data[i]
        mask = item["mask"]
        keep = draw[name] & (mask != IGNORE_INDEX) & (age > 0)
        clear, cloudy, blocked = torch.bincount(mask[keep], minlength=3).tolist()
        gray = temporal._appearance(item["image"][None])[0]
        result.append(dict(name=name, group=group, history=status, age=age, hour=int(name[11:13]),
                           luma=float(gray[0, 0, 32:96, 32:96].mean()), clear=clear, cloudy=cloudy, blocked=blocked))
    if [sum(r[k] for r in result) for k in ("clear", "cloudy", "blocked")] != [237437, 297919, 48456]:
        raise ValueError("Fitting data changed")
    return result


def replay_fold(fit, legacy, originals, history, masks, seed, fold):
    runs, source = legacy / "ibr99", legacy / "ibr94-source"
    split = folds.partition(fit, fold)
    model, _, base = coc_e8.fold_model(runs, split, seed)
    data = folds.dataset(fit, split["evaluation"])
    folder = runs / "cv" / f"{seed}-{fold}"
    if originals["trials"][folder.name] != sha256_file(folder / "trial.json"):
        raise ValueError("Frozen development trial changed")
    _, heads = coc_replay.load_controls(folder, seed, fold, base, ["weighted_temporal"])
    head = heads["weighted_temporal"]
    refs = {r["name"]: r for r in originals["frames"] if r["seed"] == seed and r["fold"] == fold}
    for batch, x, ages, _ in temporal.batches(data, model, source, history):
        pixels = x.movedim(1, -1)
        actual = head(pixels).movedim(-1, 1)
        for i, name in enumerate(batch["sample_id"]):
            ref = refs.pop(name)
            if ref["history"] != "paired":
                continue
            age = int(ages[i])
            mask = masks[history[name]["mask_id"]]
            base = x[i, :3]
            current = sky.measure(base, actual[i], mask)
            if age != ref["age"] or any(current[k] != ref["camera"][k] for k in ("visible", "cloud", "blocked")):
                raise ValueError("Held-episode scores changed")
            scores = dict(actual=current["cloud"]/current["visible"]) if current["visible"] else dict(actual=None)
            for seconds, (logits, _) in zip((336, 1200), timing.age_sweep(head, pixels[i], age, (336, 1200)),
                                             strict=True):
                view = sky.measure(base, logits, mask)
                scores[str(seconds)] = view["cloud"]/view["visible"] if view["visible"] else None
            yield name, scores
    if refs:
        raise ValueError("Incomplete development fold")


def sensitivity(rows):
    result = []
    for r in rows:
        values = r["counterfactual"]
        if len(values) != len(folds.SEEDS):
            raise ValueError("Missing model")
        if all(None not in v.values() for v in values):
            result.append(100 * (median(v["1200"] for v in values) - median(v["336"] for v in values)))
    return dict(images=len(rows), signed_cloud_shift_pp=timing.describe(result),
                absolute_cloud_shift_pp=timing.describe([abs(x) for x in result]),
                positive=sum(x > 0 for x in result), negative=sum(x < 0 for x in result))


@torch.inference_mode()
def run(fit, legacy, registered, database, out):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    manifest = legacy / "ibr94-source" / "manifest.json"
    _, cohort = timing.fit_support(fit, manifest, registered)
    original = json.loads(trex.checked(registered, timing.REGISTERED))
    history = json.loads(trex.checked(manifest, timing.MANIFEST_SHA))
    history = {name: history[name] for name in cohort}
    _, masks = coc_risk_inputs.geometry(database, history)
    observations = sample(fit, cohort)
    paired = {r["name"]: r for r in observations if r["history"] == "paired"}
    if len(paired) != 166:
        raise ValueError("Wrong paired population")
    for r in paired.values():
        r["counterfactual"] = []
    for seed in folds.SEEDS:
        for fold in range(folds.FOLDS):
            for name, scores in replay_fold(fit, legacy, original, history, masks, seed, fold):
                paired[name]["counterfactual"].append(scores)
        print(seed, len(paired), flush=True)
    rows = list(paired.values())
    write_json(out, dict(
        runtime_eligible=False, final_test_used=False, dev_only=True, code=sha256_file(__file__),
        registered=timing.REGISTERED, fit=timing.SPLIT_SHA, manifest=timing.MANIFEST_SHA, seeds=folds.SEEDS,
        cadence=describe(observations), paired=sensitivity(rows),
        by_cadence={k: sensitivity([r for r in rows if stratum(r["age"]) == k])
                    for k in ("short", "long", "isolated")},
        interpretation="The recorded hour is not solar time. Label proportions describe only sampled, "
                       "annotated sky. Fixed-pixel changes on verified pairs are not accuracy gains.",
        rows=observations))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("fit", "legacy", "registered", "database", "out"):
        parser.add_argument("--"+k, type=Path, required=True)
    run(**vars(parser.parse_args()))
