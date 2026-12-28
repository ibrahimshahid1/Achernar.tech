"""Whole-exposure, current-only scattering warnings on public fit episodes."""

from __future__ import annotations

import argparse
import io
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter

from ml.eval import coc_area_bounds as area
from ml.eval import coc_campaign as public
from ml.eval import coc_e8 as e8
from ml.eval import coc_label_audit as labels
from ml.eval import coc_local_obstruction_metrics as stats
from ml.eval import coc_obstruction_screen as obs
from ml.eval import coc_risk as risk
from ml.eval import coc_risk_inputs as inputs
from ml.eval import coc_swarm as swarm
from ml.train import coc_folds as folds

BASE_ROWS = "97612a26fee612c01c0c96a3d0c6a2950a6af161f03d2dbb15e20b67a7fde6bf"
PHOTO = ("mean", "std", "p10", "p90", "p99", "chroma", "blue_red", "white_clip", "dark")
GLOW = ("peak", "peak_radius", "core_blue_red", "halo_blue_red", "local_drop", "halo_drop")
DETAIL = tuple(
    f"{s}_{k}"
    for s in ("small", "large")
    for k in ("rms", "median", "p95", "positive_tail", "negative_tail", "hot_tile", "tile_med")
)
ARMS = {
    "native": PHOTO + GLOW + DETAIL,
    "coarse": PHOTO + GLOW + DETAIL,
    "photometry": PHOTO,
    "detail": DETAIL,
}
REFERENCE = "texture"


def summarize(rgb, active):
    """All local averages, extrema and tile statistics exclude the inactive image."""
    n = len(active)
    if (
        n not in (128, 512)
        or active.shape != (n, n)
        or active.dtype != bool
        or rgb.shape != (n, n, 3)
        or active.sum() < n * n // 8
        or not np.isfinite(rgb[active]).all()
        or np.min(rgb[active]) < 0
        or np.max(rgb[active]) > 1
    ):
        raise ValueError("Expected registered 128 or 512 RGB array")
    color = rgb[active]
    blue_red = rgb[..., 2] - rgb[..., 0]
    y = np.where(active, rgb @ np.array([0.2126, 0.7152, 0.0722]), 0.0)
    intensity = y[active]
    photo = [
        intensity.mean(),
        intensity.std(),
        *np.quantile(intensity, [0.1, 0.9, 0.99]),
        np.ptp(color, axis=1).mean(),
        blue_red[active].mean(),
        (color.min(1) >= 0.96).mean(),
        (color.max(1) < 0.07).mean(),
    ]

    def mean(width):
        mass = uniform_filter(active.astype(float), width, mode="constant")
        return uniform_filter(y, width, mode="constant") / np.maximum(mass, 1 / width**2), mass

    smooth, weight = mean(5 if n == 128 else 19)
    valid = active & (weight > 0.9)
    if not valid.any():
        raise ValueError("Insufficient registered interior")
    peak = np.unravel_index(np.argmax(np.where(valid, smooth, -1.0)), smooth.shape)
    i, j = np.ogrid[:n, :n]
    r = np.hypot(i - peak[0], j - peak[1]) / n
    core, halo, wide = [active & (r >= a) & (r < b) for a, b in ((0, 0.04), (0.04, 0.12), (0.12, 0.25))]
    if not (core.any() and halo.any() and wide.any()):
        raise ValueError("Unsupported halo geometry")
    glow = [
        smooth[peak],
        np.linalg.norm((np.asarray(peak) + 0.5) / n - 0.5),
        blue_red[core].mean(),
        blue_red[halo].mean(),
        y[core].mean() - y[halo].mean(),
        y[halo].mean() - y[wide].mean(),
    ]

    def tile_sums(z):
        return z.reshape(8, n // 8, 8, n // 8).sum((1, 3))

    tiles = tile_sums(active)
    keep = tiles >= (n // 8) ** 2 / 2
    detail = []
    for width in (3, 7) if n == 128 else (11, 27):
        local, _ = mean(width)
        residual = np.where(active, (y - local) / (0.05 + local), 0.0)
        values = residual[active]
        energy = tile_sums(abs(residual))[keep] / tiles[keep]
        if not len(energy):
            raise ValueError("No sufficiently supported tiles")
        detail.extend(
            [
                np.sqrt(np.mean(values**2)),
                *np.quantile(abs(values), [0.50, 0.95]),
                (values > 0.05).mean(),
                (values < -0.05).mean(),
                np.quantile(energy, 0.90),
                np.median(energy),
            ]
        )
    return np.asarray([*photo, *glow, *detail], dtype=float)


def features(rgb, active):
    if rgb.dtype != np.uint8 or rgb.shape != (512, 512, 3) or active.shape != (512, 512):
        raise ValueError("Expected native 8-bit image")
    tiny = active[::4, ::4]
    if not np.array_equal(active, tiny.repeat(4, 0).repeat(4, 1)):
        raise ValueError("Incompatible camera grid")
    normalized = rgb.astype(float) / 255
    high = summarize(normalized, active)
    low = summarize(normalized.reshape(128, 4, 128, 4, 3).mean((1, 3)), tiny)
    return {"native": high, "coarse": low, "photometry": high[: len(PHOTO)], "detail": high[-len(DETAIL) :]}


def load(human, manifest, database, baseline):
    roster, plan = folds.roster(human)
    if folds.fingerprint(plan) != e8.PLAN_SHA:
        raise ValueError("Incorrect public development split")
    history = public.load_json(swarm.checked(manifest, e8.MANIFEST_SHA))
    rows = public.load_json(swarm.checked(baseline, BASE_ROWS))
    prior = {r["name"]: r for r in rows}
    if len(rows) != 645 or prior.keys() != {r["sample_id"] for r in roster}:
        raise ValueError("Incorrect camera roster")
    assignments, masks = inputs.geometry(database, {name: history[name] for name in sorted(prior)})
    table, data = [], {}
    for r in roster:
        name, episode = r["sample_id"], r["split_group"]
        ref, key = prior[name], assignments[name]
        if (key, episode, plan[episode]) != (ref["mask"], ref["episode"], ref["fold"]):
            raise ValueError("Wrong geometry or episode")
        entry = {k: ref[k] for k in ("name", "episode", "fold", "gate", "history", "era")}
        entry.update(rank={}, scores=None, prospective={k: True for k in (*ARMS, REFERENCE)})
        if key is not None:
            rgb, truth = (
                np.asarray(Image.open(io.BytesIO(labels._read_asset(human, r, k)))) for k in ("image", "mask")
            )
            active = masks[key].numpy().repeat(4, 0).repeat(4, 1)
            if truth.shape != active.shape or not np.isin(truth, (0, 1, 2, 255)).all():
                raise ValueError("Unrecognized annotation")
            counts = np.bincount(truth[active & (truth < 3)], minlength=3).tolist()
            if area.bounds(counts, int(active.sum())) != ref["bounds"]:
                raise ValueError("Changed proof bounds")
            data[name] = features(rgb, active)
            entry.update(
                scores={REFERENCE: ref["scores"][REFERENCE]},
                top10={},
                texture_count={},
                prospective={REFERENCE: ref["prospective"][REFERENCE]},
            )
        else:
            if ref["gate"] != "missing":
                raise ValueError("Different camera support")
            entry.update(top10=entry["prospective"].copy(), texture_count=entry["prospective"].copy())
        table.append(entry)
    return table, data


def assess(rows, data):
    """Each cut uses predictions that exclude both outer and own episode."""
    usable = [r for r in rows if r["name"] in data]
    if len({r["name"] for r in rows}) != len(rows) or len(usable) != len(data):
        raise ValueError("Missing or repeated frame")
    plan = {}
    for r in rows:
        if plan.setdefault(r["episode"], r["fold"]) != r["fold"]:
            raise ValueError("Episode overlap")
    folds_used = sorted(set(plan.values()))
    if folds_used != list(range(folds.FOLDS)):
        raise ValueError("Missing assessment fold")
    scores, fits, cuts = {}, [], {}
    for size in (1, 2):
        for omitted in combinations(folds_used, size):
            training = [r for r in usable if r["fold"] not in omitted and r["gate"] in ("high", "low")]
            testing = [r for r in usable if r["fold"] in omitted]
            y = [r["gate"] == "high" for r in training]
            record = {"omitted": omitted, "training": [r["name"] for r in training], "models": {}}
            fits.append(record)
            for k in ARMS:
                model = risk.logistic(np.stack([data[r["name"]][k] for r in training]), y)
                record["models"][k] = model
                pred = obs.predict(np.stack([data[r["name"]][k] for r in testing]), model)
                for r, score in zip(testing, pred, strict=True):
                    scores[omitted, r["name"], k] = float(score)
    for outer in folds_used:
        inner = [r for r in usable if r["fold"] != outer]
        cuts[outer] = {
            k: risk.threshold([scores[tuple(sorted((outer, r["fold"]))), r["name"], k] for r in inner], 10)
            for k in ARMS
        }
        for r in usable:
            if r["fold"] == outer:
                for k in ARMS:
                    value = scores[(outer,), r["name"], k]
                    r["scores"][k] = value
                    r["prospective"][k] = value > cuts[outer][k]
    return fits, cuts


def analyze(rows):
    keys = [*ARMS, REFERENCE]
    budget = stats.ranking(rows, keys)
    for r in rows:
        # The repeat veto remains independent of the image-only score.
        warning = r["prospective"]
        r["fallback"] = warning[REFERENCE] or (r["history"] != "paired" and warning["native"])
    by = {
        "all": rows,
        "verified": [r for r in rows if r["history"] == "paired"],
        "unpaired": [r for r in rows if r["history"] != "paired"],
    }
    for era in sorted({r["era"] for r in rows}):
        by[era] = [r for r in rows if r["era"] == era]
    fallbacks = [r for r in rows if r["fallback"] and not r["prospective"][REFERENCE]]
    return {
        "budget": budget,
        "added_by_fallback": dict(Counter(r["gate"] for r in fallbacks)),
        "warnings": {
            label: {
                mode: stats.warning_summary(part, mode, keys)
                for mode in ("prospective", "texture_count", "top10")
            }
            for label, part in by.items()
        },
        "paired_differences": {
            k: stats.warning_delta(rows, "native", k, "texture_count", stats.GATES[:3])
            for k in (REFERENCE, "coarse", "photometry", "detail")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("human", "manifest", "database", "baseline", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = vars(parser.parse_args())
    out = args.pop("output")
    rows, x = load(**args)
    fits, cuts = assess(rows, x)
    public.save(
        out,
        {
            "dev_only": True,
            "runtime_eligible": False,
            "final_test_used": False,
            "post_inspection": True,
            "arms": ARMS,
            "baseline_hash": BASE_ROWS,
            "plan": e8.PLAN_SHA,
            "manifest": e8.MANIFEST_SHA,
            "source": public.digest(Path(__file__).read_bytes()),
            "features": {k: {a: v.tolist() for a, v in point.items()} for k, point in x.items()},
            "fits": fits,
            "cuts": cuts,
            "result": analyze(rows),
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
