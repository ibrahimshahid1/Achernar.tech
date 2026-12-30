"""Compare fixed-aperture appearance across cameras and replay the E8 fitting sample."""
from __future__ import annotations

import json
import numpy as np
import torch

from ml.coc import IGNORE_INDEX
from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_kho_inputs as cache
from ml.eval import coc_kho_intervention as probe
from ml.train import coc_folds as folds, coc_residual as residual, coc_temporal as temporal


FEATURES = ("red", "green", "blue", "detail", "texture", "local_mean",
            "luma", "red_minus_blue", "green_excess")


def extend(x):
    """Native input units after 128-grid resizing. Last three columns are descriptive."""
    r, g, b = x[..., :3].T
    return np.column_stack((x, x[:, :3] @ np.asarray(probe.LUMA), r-b, g-(r+b)*.5))


def profile(x, reference=None):
    """All rows have equal weight within the specified population."""
    if not len(x):
        return {"count": 0}
    levels = np.percentile(x, [5, 50, 95], axis=0)
    stats = {k: dict(q05=float(lo), median=float(mid), q95=float(hi))
             for k, (lo, mid, hi) in zip(FEATURES, levels.T, strict=True)}
    if reference is not None:
        lo, hi = np.percentile(reference, [5, 95], axis=0)
        for j, key in enumerate(FEATURES):
            stats[key].update(below_fit_q05=int((x[:, j] < lo[j]).sum()),
                              above_fit_q95=int((x[:, j] > hi[j]).sum()))
    return dict(count=len(x), features=stats)


def fitting(fit, legacy, seed):
    heads, _ = probe.load_heads(legacy, seed)
    metadata = json.loads((legacy / "ibr99" / "validation" / str(seed) / "trial.json").read_text())
    path = legacy / "ibr94-source" / "manifest.json"
    if sha256_file(path) != metadata["manifest"]:
        raise ValueError("Predecessor manifest changed")
    history = json.loads(path.read_text())
    rows, _ = folds.roster(fit)
    names = [r["sample_id"] for r in rows]
    chosen = residual.selection(names)
    data = folds.dataset(fit, names)
    features, labels, disks = [], [], []
    for i, name in enumerate(names):
        previous = history[name]
        if not previous or not 0 < previous["seconds"] <= temporal.MAX_AGE:
            continue
        item = data[i]
        rgb, mask = item["image"][None], item["mask"]
        gray, detail, texture = temporal._appearance(rgb)
        full = torch.cat((rgb, detail, texture, temporal._mean(gray, 9)), dim=1)[0].movedim(0, -1)
        keep = chosen[name] & (mask != IGNORE_INDEX)
        features.append(full[keep])
        labels.append(mask[keep])
        disks.append(full[cache.MASK].double().mean(0))
    pixels, truth = torch.cat(features), torch.cat(labels)
    head = heads["weighted_current"]
    counts = torch.bincount(truth, minlength=3).tolist()
    if (counts != metadata["fit_pixels"] or len(disks) != 637
            or not torch.allclose(pixels.mean(0), head.mean[3:9], atol=1e-6, rtol=0)
            or not torch.allclose(pixels.std(0, unbiased=False).clamp_min(.001),
                                  head.scale[3:9], atol=1e-6, rtol=0)):
        raise ValueError("Could not reproduce E8 fitting sample")
    full = metadata["fit_counts"]
    result = dict(manifest=metadata["manifest"], fit_split=folds.SPLIT_SHA, pixels=counts,
                  counts_for_weights=full, weight_cloud_over_clear=(full[0]/full[1])**.5,
                  appearance_mean=head.mean[3:9].tolist(), appearance_scale=head.scale[3:9].tolist(),
                  by_labeled_pixel={name: profile(extend(pixels[truth == i].numpy()))
                                    for i, name in enumerate(("clear", "cloudy", "obstructed"))})
    return result, extend(torch.stack(disks).numpy())


def khonet(folder, ordered):
    data = np.load(folder / "appearance.npy", mmap_mode="r")
    names = json.loads((folder / "roster.json").read_text())
    if (data.shape != (len(names), cache.PIXELS, 6) or data.dtype != np.float32
            or sorted(names) != ordered):
        raise ValueError("Appearance rows differ from diagnostic cohort")
    index = {n: i for i, n in enumerate(names)}
    means = data.mean(axis=1, dtype=np.float64)
    if not np.isfinite(means).all():
        raise ValueError("Invalid appearance cache")
    return extend(means[[index[n] for n in ordered]])
