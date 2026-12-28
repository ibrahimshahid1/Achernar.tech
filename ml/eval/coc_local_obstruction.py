"""Nested development-only patch warning study with frozen persistence controls."""

from __future__ import annotations

import argparse
import csv
import io
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.special import expit

from ml.eval import coc_area_bounds as area
from ml.eval import coc_campaign as public
from ml.eval import coc_e8 as e8
from ml.eval import coc_label_audit as labels
from ml.eval import coc_local_obstruction_features as patch
from ml.eval import coc_local_obstruction_metrics as stats
from ml.eval import coc_risk as risk
from ml.eval import coc_risk_inputs as inputs
from ml.eval import coc_swarm as swarm
from ml.train import coc_folds as folds

TEXTURE_SHA = "b9b2bbb6365933f50ba7c2e83dbccd3db2aa7c009bd17eca9f9e1008e8defcb5"
DESIGN_SHA = "3f8db1c47e28b31d377a85c5e88d3517b3777dd34e4ae352e8a8e5663d480cfe"
ADDENDUM_SHA = "822977d62b76956f780a2babfcdccbda93ac7122d96a1cc290088f924617198c"
METHODS = ("native", "coarse128", "pooled", "position")
WARNING_METHODS = (*METHODS, "texture")
MODES = ("prospective", "top10", "texture_count")
PIXEL_METHODS = (*METHODS, "native_permuted")
FIT_CAP = 64


@dataclass
class Frame:
    name: str
    episode: str
    fold: int
    era: str
    mask: str | None
    bounds: dict | None
    inputs: dict | None
    labels: np.ndarray | None
    fit_index: np.ndarray | None


def texture_rows(path, catalog, plan):
    data = public.load_json(swarm.checked(path, TEXTURE_SHA))
    public.require(
        data["dev_only"] and not data["runtime_eligible"] and not data["final_test_used"],
        "Texture scores must be development-only",
    )
    lookup = {r["sample_id"]: r for r in catalog}
    by_image = {}
    for row in data["rows"]:
        native = lookup[row["name"]]
        public.require(
            row["group"] == native["split_group"] and row["fold"] == plan[row["group"]],
            "Texture episode/fold mismatch",
        )
        seeds = by_image.setdefault(row["name"], {})
        public.require(row["seed"] not in seeds, "Duplicate texture seed")
        seeds[row["seed"]] = row
    public.require(
        by_image.keys() == lookup.keys() and data["features"].keys() <= lookup.keys(), "Wrong texture roster"
    )
    result = {}
    for name, seeds in by_image.items():
        public.require(set(seeds) == set(folds.SEEDS), "Missing or extra texture seed")
        rows = list(seeds.values())
        gates = {r["gate"] for r in rows}
        public.require(len(gates) == 1, "Inconsistent texture proof outcomes")
        values = [r["scores"]["persistence"] for r in rows if r["scores"] is not None]
        public.require(
            not values or (np.isfinite(values).all() and min(values) >= 0 and max(values) <= 1),
            "Invalid texture scores",
        )
        features = data["features"].get(name)
        public.require((features is not None) == bool(values), "Texture feature availability differs")
        history_status = "missing_geometry" if features is None else features["status"]
        if features is not None:
            public.require(
                (history_status == "paired") == (features["persistence"] is not None),
                "Unexpected texture history status",
            )
        result[name] = {
            "gate": next(iter(gates)),
            "score": float(np.median(values)) if values else None,
            "scored_seeds": len(values),
            "prospective": sum("persistence" in r["flagged"] for r in rows) >= 2,
            "history": history_status,
        }
    return result


def pick_samples(target, name):
    order = np.random.default_rng(patch.seed(name)).permutation(len(target))
    return np.concatenate([order[target[order] == k][:FIT_CAP] for k in range(3)])


def read_frames(human, catalog, plan, assignments, masks):
    distance = {}
    for key, tiny in masks.items():
        active = tiny.numpy().repeat(patch.STEP, 0).repeat(patch.STEP, 1)
        distance[key] = (active, patch.footprint_distance(active))

    for row in sorted(catalog, key=lambda r: r["sample_id"]):
        name, episode = row["sample_id"], row["split_group"]
        fold, era, mask = plan[episode], row["camera_era"], assignments[name]
        if mask is None:
            yield Frame(name, episode, fold, era, mask, None, None, None, None)
            continue

        img = labels._read_asset(human, row, "image")
        mask_bytes = labels._read_asset(human, row, "mask")
        rgb = np.asarray(Image.open(io.BytesIO(img)).convert("RGB"))
        truth = np.asarray(Image.open(io.BytesIO(mask_bytes)))
        active, edge = distance[mask]
        public.require(
            truth.shape == active.shape
            and truth.dtype == np.uint8
            and np.isin(truth, (0, 1, 2, public.UNKNOWN)).all()
            and active.any(),
            "Unexpected registered survey support",
        )
        counts = np.bincount(truth[active & (truth < 3)], minlength=3).tolist()
        proof = area.bounds(counts, int(active.sum()))
        coordinates, features = patch.features(rgb, active, name, edge)
        target = truth[coordinates]
        index = pick_samples(target, name)
        yield Frame(name, episode, fold, era, mask, proof, features, target, index)


def train(frames, omitted):
    chosen = [f for f in frames if f.fold not in omitted and f.inputs is not None]
    target = np.concatenate([f.labels[f.fit_index] for f in chosen])
    public.require(len(chosen) and set(target) == {0, 1, 2}, "Missing fitting classes")
    models = {}
    for method in METHODS:
        feature_rows = [
            np.repeat(f.inputs[method], len(f.fit_index), axis=0)
            if method == "pooled"
            else f.inputs[method][f.fit_index]
            for f in chosen
        ]
        models[method] = risk.logistic(np.concatenate(feature_rows), target == 2)
    return models, {
        "fit_episodes": sorted({f.episode for f in chosen}),
        "fit_images": len(chosen),
        "fit_class_samples": np.bincount(target, minlength=3).tolist(),
    }


def linearized(model):
    slope = np.asarray(model["coef"][1:]) / model["scale"]
    intercept = model["coef"][0] - model["center"] @ slope
    return slope.astype(np.float32), np.float32(intercept)


def predict(frame, models):
    """Patch logits see RGB descriptors or placement alone. No target is used."""
    result = {}
    for key, x in frame.inputs.items():
        slope, intercept = models[key]
        result[key] = expit(x @ slope + intercept)
    return result


def crossfit(frames):
    """Reuse each two-fold exclusion in both directions for calibration."""
    class_hist = {}
    frame_scores = {}
    outer_arrays = {}
    receipts = {}
    fold_ids = range(folds.FOLDS)
    for omitted in [*((f,) for f in fold_ids), *combinations(fold_ids, 2)]:
        models, provenance = train(frames, omitted)
        receipts["-".join(map(str, omitted))] = dict(omitted=list(omitted), models=models, **provenance)
        model = {k: linearized(v) for k, v in models.items()}
        for out in omitted:
            selected = [f for f in frames if f.fold == out and f.inputs is not None]
            scalars = {}
            hists = {k: np.zeros(stats.BINS, np.int64) for k in METHODS}
            for frame in selected:
                raw = predict(frame, model)
                scalars[frame.name] = {k: float(v.mean(dtype=np.float64)) for k, v in raw.items()}
                bins = {k: np.broadcast_to(stats.score_bins(v), frame.labels.shape) for k, v in raw.items()}
                if len(omitted) == 1:
                    outer_arrays[frame.name] = bins
                else:
                    visible = frame.labels < 2
                    for k in METHODS:
                        hists[k] += np.bincount(bins[k][visible], minlength=stats.BINS)
            frame_scores[omitted, out] = scalars
            if len(omitted) == 2:
                class_hist[omitted, out] = hists
        print(f"Finished fits omitting {omitted}", flush=True)
    return frame_scores, outer_arrays, class_hist, receipts


def cuts(frames, scores, class_hist, outer):
    parts = [f for f in range(folds.FOLDS) if f != outer]
    bundles = [(tuple(sorted((outer, inner))), inner) for inner in parts]
    assembled = {ident: s for b in bundles for ident, s in scores[b].items()}
    expected = {f.name for f in frames if f.fold != outer and f.inputs is not None}
    public.require(
        assembled.keys() == expected and sum(len(scores[b]) for b in bundles) == len(assembled),
        "Leaked or repeated inner score",
    )
    image = {k: risk.threshold([x[k] for x in assembled.values()], 10) for k in METHODS}
    pixel = {k: stats.pixel_cut(sum(class_hist[b][k] for b in bundles)) for k in METHODS}
    return {
        "outer": outer,
        "calibration_parts": [list(b[0]) for b in bundles],
        "calibration_images": len(assembled),
        "image": image,
        "pixel": pixel,
    }


def evaluation_rows(frames, texture, scalars, bins, calibrations):
    hists = {k: np.zeros((3, stats.BINS), np.int64) for k in PIXEL_METHODS}
    rows = []
    for frame in frames:
        baseline = texture[frame.name]
        gate = "missing" if frame.bounds is None else frame.bounds["gate"]
        public.require(
            gate == baseline["gate"] and ((frame.bounds is None) == (baseline["score"] is None)),
            "Frozen persistence proof status differs",
        )
        result = {
            "name": frame.name,
            "episode": frame.episode,
            "fold": frame.fold,
            "era": frame.era,
            "mask": frame.mask,
            "bounds": frame.bounds,
            "gate": gate,
            "history": baseline["history"],
            "texture_scored_seeds": baseline["scored_seeds"],
            "pixels": None,
            "scores": None,
            "rank": {},
        }
        if frame.inputs is None:
            result.update({mode: {k: True for k in WARNING_METHODS} for mode in MODES})
        else:
            cut = calibrations[frame.fold]
            key = ((frame.fold,), frame.fold)
            raw = scalars[key][frame.name]
            plane = bins[frame.name]
            order = np.random.default_rng(patch.seed(frame.name + "/permute")).permutation(len(frame.labels))
            scores = {**plane, "native_permuted": plane["native"][order]}
            pixel_counts = {}
            for method, index in scores.items():
                hist = stats.histogram(index, frame.labels)
                hists[method] += hist
                bin_cut = cut["pixel"]["native" if method == "native_permuted" else method]
                pixel_counts[method] = np.column_stack(
                    (hist[:, : bin_cut + 1].sum(1), hist[:, bin_cut + 1 :].sum(1))
                ).tolist()
            result.update(
                scores=dict(**raw, texture=baseline["score"]),
                pixels=pixel_counts,
                top10={},
                texture_count={},
                prospective={
                    **{k: raw[k] > cut["image"][k] for k in METHODS},
                    "texture": baseline["prospective"],
                },
            )
        rows.append(result)
    return rows, hists


def summarize(rows, histograms):
    groups = dict(
        all=rows,
        verified_pair=[r for r in rows if r["history"] == "paired"],
        no_verified_pair=[r for r in rows if r["history"] != "paired"],
        **{era: [r for r in rows if r["era"] == era] for era in sorted({r["era"] for r in rows})},
    )
    masks = {k: [r for r in rows if r["mask"] == k] for k in sorted({r["mask"] for r in rows if r["mask"]})}
    return {
        "warnings": {
            name: {mode: stats.warning_summary(group, mode, WARNING_METHODS) for mode in MODES}
            for name, group in groups.items()
        },
        "warning_effect": {
            name: {
                mode: {
                    f"native_minus_{k}": stats.warning_delta(group, "native", k, mode, stats.GATES[:3])
                    for k in WARNING_METHODS
                    if k != "native"
                }
                for mode in MODES[1:]
            }
            for name, group in groups.items()
        },
        "footprints": {
            k: stats.warning_summary(footprint, "texture_count", WARNING_METHODS)
            for k, footprint in masks.items()
        },
        "pixels": stats.pixel_summary(rows, histograms, PIXEL_METHODS),
        "pixel_effect": {
            f"native_minus_{k}": stats.pixel_delta(rows, "native", k) for k in PIXEL_METHODS if k != "native"
        },
        "score_histogram": {k: v.tolist() for k, v in histograms.items()},
    }


def rank_csv(path, rows):
    fields = [
        "name",
        "episode",
        "fold",
        "era",
        "mask",
        "history",
        "texture_scored_seeds",
        "gate",
        "lower",
        "upper",
    ]
    metrics = ["score", "rank", *MODES]
    columns = [f"{m}_{k}" for m in metrics for k in WARNING_METHODS]
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields + columns)
        writer.writeheader()
        for r in sorted(rows, key=lambda q: (q["fold"], q["rank"].get("native", float("inf")), q["name"])):
            base = {k: r[k] for k in fields[:-2]}
            lo, hi = (None, None) if r["bounds"] is None else r["bounds"]["blocked_range"]
            more = {"score": r["scores"] or {}, **{m: r[m] for m in metrics[1:]}}
            writer.writerow(
                dict(
                    base,
                    lower=lo,
                    upper=hi,
                    **{f"{m}_{k}": more[m].get(k) for m in metrics for k in WARNING_METHODS},
                )
            )


def run(human, manifest, database, texture, design, addendum, output):
    swarm.checked(design, DESIGN_SHA)
    swarm.checked(addendum, ADDENDUM_SHA)
    human = human.resolve(strict=True)
    catalog, plan = folds.roster(human)
    public.require(folds.fingerprint(plan) == e8.PLAN_SHA, "Changed development plan")
    history = public.load_json(swarm.checked(manifest, e8.MANIFEST_SHA))
    names = {r["sample_id"] for r in catalog}
    public.require(names <= history.keys(), "Wrong geometry roster")
    assignments, masks = inputs.geometry(database, {n: history[n] for n in sorted(names)})
    frozen = texture_rows(texture, catalog, plan)
    output.mkdir(exist_ok=False)
    frames = list(read_frames(human, catalog, plan, assignments, masks))
    public.require(
        len(frames) == 645 and len({f.episode for f in frames}) == 137, "Changed development cohort"
    )
    print("Extracted descriptors from registered current images", flush=True)
    scalar, bins, inner, receipts = crossfit(frames)
    calibrations = {f: cuts(frames, scalar, inner, f) for f in range(folds.FOLDS)}
    rows, hists = evaluation_rows(frames, frozen, scalar, bins, calibrations)
    budgets = stats.ranking(rows, WARNING_METHODS)
    public.save(output / "rows.json", rows)
    rank_csv(output / "ranked.csv", rows)
    report = summarize(rows, hists)
    source = {
        Path(m.__file__).name: public.digest(Path(m.__file__).read_bytes()) for m in (patch, stats, risk)
    }
    source[Path(__file__).name] = public.digest(Path(__file__).read_bytes())
    public.save(
        output / "summary.json",
        dict(
            **swarm.FLAGS,
            design=DESIGN_SHA,
            design_addendum=ADDENDUM_SHA,
            texture=TEXTURE_SHA,
            manifest=e8.MANIFEST_SHA,
            plan=e8.PLAN_SHA,
            geometry=folds.fingerprint(assignments),
            catalog=folds.fingerprint(
                {r["sample_id"]: [r["image_sha256"], r["mask_sha256"]] for r in catalog}
            ),
            source=source,
            fits=receipts,
            calibrations=calibrations,
            budget=budgets,
            frames=len(rows),
            episodes=len(plan),
            pixel_histogram_bins=stats.BINS,
            patch_columns=patch.PATCH_COLUMNS,
            position_columns=patch.POSITION_COLUMNS,
            rows=public.digest((output / "rows.json").read_bytes()),
            **report,
        ),
    )
    print(public.digest((output / "summary.json").read_bytes()), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("human", "manifest", "database", "texture", "design", "addendum", "output"):
        cli.add_argument("--" + arg, type=Path, required=True)
    run(**vars(cli.parse_args()))
