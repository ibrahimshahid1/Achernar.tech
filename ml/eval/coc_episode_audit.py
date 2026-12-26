"""Exploratory comparison of shared E5 errors and fitting-set support.

This never trains or selects a model. The four validation episodes were
chosen by their absolute shared-miss counts. Tiles are context descriptors,
not claims of label equivalence or independent statistical observations.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ml.coc import CLASS_NAMES, IGNORE_INDEX
from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_episode_replay as replay, coc_native as native
from ml.eval.coc_geometry_audit import MASKS, content_zones
from ml.eval.coc_label_audit import _contamination_geometry, _read_asset

REGISTRATION = "ec857ba4202d1aa89481df0e4062e45dad2e7b9336ea5f945a43fdcc4e96d21c"
INTERRUPT = "5ea662fa064686c7720a6b6ecb87c2caf1d8f82a109a6da011dd317433a7e9a9"
# Native row-major labels, without archive metadata or compression differences.
PREDICTIONS = {
    "fit": "be764c09bae832e7a3ddad2cd4447db00fcc0d437f7b22fb1a8e65649f0b64ea",
    "validation": "b32dafbbb366019d6682ac2a65d9adf032791742e9447f7b53854fec17f6d0ef",
}
DATES = ("2024-07-14", "2019-12-19", "2020-08-04", "2018-05-29")
TILE = 32
FEATURES = ("red", "green", "blue", "contrast", "gradient", "relative_luma", "radius")
COUNT_FIELDS = ("pixels", "missed", "all_sky", "all_cloud", "interior", "interior_missed",
                "outside", "outside_missed", "edge", "edge_missed", "conflicts", "labeled",
                "sky", "cloud", "all_correct", "sky_votes_on_misses")


def events_at(sample, intervals):
    """Join filename timestamps to the publisher's half-open [start, end) events."""
    return sorted({r["reason"] for r in intervals if r["start"] <= sample < r["end"]})


def read_votes(path, role, rows, receipts):
    with np.load(path, allow_pickle=False) as f:
        meta, predictions = json.loads(str(f["metadata"])), f["votes"]
    if (meta["role"] != role or meta["split"] != replay.e5.SPLIT_SHA
            or meta["classes"] != list(CLASS_NAMES) or meta["receipts"] != replay.RECEIPTS
            or list(meta["trials"]) != list(replay.TRIALS)
            or meta["trials"] != receipts
            or meta["samples"] != [r["sample_id"] for r in rows]
            or meta["counts"] != [r["pixel_counts"]["2"] for r in rows]):
        raise ValueError("Prediction archive has the wrong identity, order or support")
    if (predictions.dtype != np.uint8 or predictions.shape != (len(replay.TRIALS), sum(meta["counts"]))
            or np.any(predictions >= len(CLASS_NAMES))):
        raise ValueError("Invalid class counts or values")
    if hashlib.sha256(predictions.tobytes()).hexdigest() != PREDICTIONS[role]:
        raise ValueError("Predictions differ from the E5 training-host replay")
    return np.split(predictions, np.cumsum(meta["counts"])[:-1], axis=1), meta["replay_sha256"]


def vote_maps(mask, predictions):
    """Map compact row-major predictions back onto the original partial labels."""
    positive = mask == native.CONTAMINATION
    if predictions.shape != (len(replay.TRIALS), positive.sum()):
        raise ValueError("Prediction grid does not match contamination labels")
    missed = np.zeros_like(positive)
    missed[positive] = (predictions != native.CONTAMINATION).all(0)
    return positive, missed


def tiles(a):
    if a.shape[:2] != (512, 512):
        raise ValueError("Expected native 512 grid")
    size = 512 // TILE
    return a.reshape(size, TILE, size, TILE, *a.shape[2:]).swapaxes(1, 2).reshape(-1, TILE, TILE, *a.shape[2:])


def describe_tiles(rgb, mask, missed):
    """RGB descriptors are independent of class and prediction. Counts stay native."""
    color = tiles(rgb).astype(np.float64)
    luma = color @ np.array([.299, .587, .114])
    gradient = sum(np.abs(np.diff(luma, axis=axis)).mean((1, 2)) for axis in (1, 2)) / 2
    y, x = np.indices((512 // TILE, 512 // TILE)).reshape(2, -1)
    radius = np.hypot((x + .5) * TILE - 256, (y + .5) * TILE - 256) / 256
    features = np.column_stack((color.mean((1, 2)), luma.std((1, 2)), gradient,
                                luma.mean((1, 2)) - luma.mean(), radius))
    labels = tiles(mask)
    counts = np.stack([(labels == i).sum((1, 2)) for i in range(len(CLASS_NAMES))], axis=1)
    return features, counts, tiles(missed).sum((1, 2))


def frame(root, row, predictions, geometry, zones):
    mask = np.asarray(Image.open(io.BytesIO(_read_asset(root, row, "mask"))))
    rgb = np.asarray(Image.open(io.BytesIO(_read_asset(root, row, "image"))).convert("RGB"))
    source = json.loads(_read_asset(root, row, "annotation"))
    annotation = _contamination_geometry(source, mask)
    positive, missed = vote_maps(mask, predictions)
    interior = native.interior(mask)
    if geometry is None:
        if positive.any():
            raise ValueError("Missing geometry for a contamination image")
        # The sole unregistered crop has no contamination support.
        zone = np.full(mask.shape, -1, dtype=np.int8)
    else:
        zone = zones[geometry]
    sky_votes = (predictions == native.SKY).sum(0)
    result = dict(id=row["sample_id"], episode=row["split_group"].split(":")[1],
                  era=row["camera_era"], geometry=geometry, pixels=int(positive.sum()),
                  missed=int(missed.sum()), labeled=int((mask != IGNORE_INDEX).sum()),
                  sky=int((mask == native.SKY).sum()), cloud=int((mask == native.CLOUD).sum()),
                  conflicts=annotation["conflict_pixels"], events=annotation["events"],
                  only_contamination=bool(positive.any() and (mask[mask != IGNORE_INDEX] == native.CONTAMINATION).all()),
                  all_correct=int((predictions == native.CONTAMINATION).all(0).sum()),
                  all_sky=int((sky_votes == len(replay.TRIALS)).sum()),
                  all_cloud=int((predictions == native.CLOUD).all(0).sum()),
                  sky_votes_on_misses=int(sky_votes[missed[positive]].sum()))
    for key, region in (("interior", interior), ("edge", zone == 1), ("outside", zone == 0)):
        result[key] = int((region & positive).sum())
        result[key + "_missed"] = int((region & missed).sum())
    return result, describe_tiles(rgb, mask, missed)


def distinct_neighbors(features, groups, queries, candidates, k=3):
    """Return nearest tile and kth episode distance, excluding query's whole group."""
    ref = candidates[np.argsort(groups[candidates], kind="stable")]
    ids, starts = np.unique(groups[ref], return_index=True)
    if len(ids) < k:
        raise ValueError("Too few distinct reference episodes")
    values = features[ref]
    sq = np.einsum("ij,ij->i", values, values)
    nearest, distances = [], []
    for offset in range(0, len(queries), 96):
        positions = queries[offset:offset+96]
        batch = features[positions]
        delta = -2 * (batch @ values.T)
        delta += sq
        delta += np.einsum("ij,ij->i", batch, batch)[:, None]
        delta[groups[positions, None] == groups[ref]] = np.inf
        best = np.minimum.reduceat(delta, starts, axis=1)
        kth = np.partition(best, k-1, axis=1)[:, k-1]
        if not np.isfinite(kth).all():
            raise ValueError("Insufficient other-episode coverage")
        nearest.extend(ref[delta.argmin(1)])
        distances.extend(np.sqrt(np.maximum(kth, 0)))
    return np.asarray(nearest, dtype=int), np.asarray(distances)


def summarize(rows):
    result = {k: sum(r[k] for r in rows) for k in COUNT_FIELDS}
    return {**result, "frames": len(rows), "bearing": sum(r["pixels"] > 0 for r in rows),
            "episodes": len({r["episode"] for r in rows}),
            "bearing_episodes": len({r["episode"] for r in rows if r["pixels"]}),
            "miss_rate": result["missed"] / result["pixels"] if result["pixels"] else None}


def compare_tiles(frames, arrays, *, pool_eras=False, position=True, equal_tiles=False):
    """Compare to three different fit episodes per class, independent of vote counts."""
    x, counts, missed = [np.concatenate(a) for a in zip(*arrays, strict=True)]
    groups = np.repeat(np.unique([f["episode"] for f in frames], return_inverse=True)[1], 256)
    fitting = np.repeat([f["role"] == "fit" for f in frames], 256)
    era = np.repeat([f["era"] for f in frames], 256)
    if not position:
        x = x[:, :-1]
    if pool_eras:
        era = np.zeros_like(fitting, dtype=int)
    totals = counts.sum(1)
    reference = fitting & (totals >= 64) & (counts.max(1) >= .9 * totals)
    labels = counts.argmax(1)
    rng = np.random.default_rng(90)
    result = {}
    for epoch in np.unique(era):
        ref = reference & (era == epoch)
        query = np.flatnonzero((counts[:, 2] > 0) & (era == epoch))
        sigma = x[ref].std(0)
        if not np.all(sigma > 0):
            raise ValueError("Degenerate reference descriptors")
        z = (x - x[ref].mean(0)) / sigma
        nearest, distances = [], []
        # A sensitivity check for unequal density of labeled comparison tiles.
        limit = np.bincount(labels[ref], minlength=len(CLASS_NAMES)).min()
        for label in range(len(CLASS_NAMES)):
            candidates = np.flatnonzero(ref & (labels == label))
            if equal_tiles:
                candidates = rng.choice(candidates, size=limit, replace=False)
            member, distance = distinct_neighbors(z, groups, query, candidates)
            nearest.append(member)
            distances.append(distance)
        dist = np.column_stack(distances)
        # Reference distribution weights each contamination pixel once.
        weights = counts[query, 2]
        train = fitting[query]
        order = np.argsort(dist[train, 2])
        cum = weights[train][order].cumsum()
        cutoff = dist[train, 2][order[np.searchsorted(cum, .95 * cum[-1])]]
        outside = dist[:, 2] > cutoff
        closest = dist.argmin(1)
        for idx in np.unique(query // 256):
            local = np.flatnonzero(query // 256 == idx)
            tile = query[local]
            bad = missed[tile]
            anchor = local[np.argmax(bad if bad.any() else weights[local])]
            result[frames[idx]["id"]] = dict(
                remote=int(weights[local][outside[local]].sum()),
                remote_missed=int(bad[outside[local]].sum()),
                support_by_class=np.bincount(closest[local], weights=weights[local], minlength=3).astype(int).tolist(),
                misses_by_class=np.bincount(closest[local], weights=bad, minlength=3).astype(int).tolist(),
                example=dict(tile=int(query[anchor] % 256), pixels=int(weights[anchor]),
                             missed=int(missed[query[anchor]]), distances=dist[anchor].tolist(),
                             neighbors=[{"id": frames[int(q[anchor] // 256)]["id"],
                                         "tile": int(q[anchor] % 256)} for q in nearest]))
    return result


def support_summary(rows, method):
    examples = [f[method] for f in rows if f["pixels"]]
    return {"remote": sum(x["remote"] for x in examples),
            "remote_missed": sum(x["remote_missed"] for x in examples),
            **{k: [sum(x[k][i] for x in examples) for i in range(3)]
               for k in ("support_by_class", "misses_by_class")}}


def audit(human, e5_root, votes, registration, masks, interrupt):
    if sha256_file(registration) != REGISTRATION or sha256_file(masks) != MASKS:
        raise ValueError("Unverified registration or content masks")
    assignments = json.loads(registration.read_text())["images"]
    if sha256_file(interrupt) != INTERRUPT:
        raise ValueError("Unexpected publisher event log")
    with interrupt.open(newline="") as f:
        intervals = list(csv.DictReader(f))
    with np.load(masks, allow_pickle=False) as src:
        zones = {k: content_zones(src[k]).repeat(4, 0).repeat(4, 1) for k in src.files}
    reports = {}
    for key, expected in replay.RECEIPTS.items():
        file = e5_root / (key + ".json")
        if sha256_file(file) != expected:
            raise ValueError("Expected E5 receipts")
        reports[key] = json.loads(file.read_text())
    receipts = {k: reports["assessment"]["trials"][k]["artifact"]["checkpoints"]["last"]["sha256"]
                for k in replay.TRIALS}
    frames, arrays, sources = [], [], {}
    for role in replay.ROLES:
        _, _, rows = replay.roster(human, role)
        path = votes / (role + ".npz")
        predictions, source = read_votes(path, role, rows, receipts)
        sources[role] = {"votes_sha256": sha256_file(path), "source_sha256": source}
        for row, pred in zip(rows, predictions, strict=True):
            reg = assignments[row["sample_id"]]
            if reg and (reg["split"] != row["split"] or reg["best_offset_yx_4px"] != [0, 0]):
                raise ValueError("Geometry mismatch")
            result, data = frame(human, row, pred, reg["geometry"] if reg else None, zones)
            frames.append({**result, "role": role, "interrupt": events_at(row["sample_id"], intervals)})
            arrays.append(data)
        print(role, len(rows), flush=True)
    if len({d["source_sha256"] for d in sources.values()}) != 1:
        raise ValueError("Replay code differs by role")

    validation = [f for f in frames if f["role"] == "validation"]
    fit = [f for f in frames if f["role"] == "fit"]
    if {f["episode"] for f in validation}.intersection(f["episode"] for f in fit):
        raise ValueError("Shared fitting and validation episode")
    for ep, ref in reports["overlap"]["by_episode"].items():
        t = summarize([f for f in validation if f["episode"] == ep.split(":")[1]])
        if (t["pixels"], t["missed"]) != (ref["pixels"], ref["missed_all_12"]):
            raise ValueError("Episode counts differ from E5")
    variants = {"same_era": {}, "no_radius": {"position": False}, "both_eras": {"pool_eras": True},
                "equal_tiles": {"equal_tiles": True}}
    for key, params in variants.items():
        values = compare_tiles(frames, arrays, **params)
        for f in frames:
            if f["pixels"]:
                f[key] = values[f["id"]]
        print(key, len(values), flush=True)

    groups = {"fit": fit, "validation": validation,
              "four": [f for f in validation if f["episode"] in DATES],
              "other": [f for f in validation if f["episode"] not in DATES]}
    for date in DATES:
        group = [r for r in validation if r["episode"] == date]
        groups[date] = group
        groups[date + "_fit"] = [f for f in fit if f["era"] == group[0]["era"]]
        groups[date + "_geometry"] = [f for f in fit if f["geometry"] in {r["geometry"] for r in group}]
    for era in ("before", "after"):
        groups[era + "_fit"] = [f for f in fit if f["era"] == era + "_geometry_change"]
    # Counts, not probabilities of independent examples. Each role is kept separate.
    for key, group in list(groups.items()):
        for label, subset in (("isolated", [f for f in group if f["only_contamination"]]),
                              ("mixed", [f for f in group if f["pixels"] and not f["only_contamination"]]),
                              ("large", [f for f in group if f["pixels"] >= 512**2 // 8]),
                              ("cover", [f for f in group if "cover" in f["interrupt"]]),
                              ("no_cover_log", [f for f in group if "cover" not in f["interrupt"]])):
            groups[key + "_" + label] = subset
    summary = {k: {**summarize(g), **{v: support_summary(g, v) for v in variants}} for k, g in groups.items()}
    return {"scope": "IBR-90 exploratory support audit of native E5 contamination labels",
            "fit_is_in_sample": True, "final_test_used": False, "runtime_eligible": False,
            "interrupt_interval": "[start, end)",
            "dates": DATES, "class_order": CLASS_NAMES, "tile": TILE, "features": FEATURES,
            "registration_sha256": REGISTRATION, "masks_sha256": MASKS, "interrupt_sha256": INTERRUPT,
            "audit_sha256": sha256_file(Path(__file__)), "sources": sources,
            "split": replay.e5.SPLIT_SHA, "summary": summary, "frames": frames}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("human", "e5-root", "votes", "registration", "masks", "interrupt", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    args = vars(cli.parse_args())
    dest = args.pop("out")
    document = json.dumps(audit(**args), allow_nan=False, indent=2)
    with dest.open("x") as stream:
        stream.write(document + "\n")
