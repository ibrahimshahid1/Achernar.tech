"""Challenge the frozen public review copy rule with hidden published regions.

Use only after freezing both blind reviews. Each spatial partition scores
every known camera pixel once. The training side only vetoes a suggestion.
Nothing generated here becomes a label, draft, or training input.
"""
from __future__ import annotations

import argparse
import io
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from ml.eval import coc_campaign as c, coc_review_bundle as bundle

# Independently issued for the 50-image two-pass review, prior to this replay.
FIRST = "026e94b13a442cd9ddf9e40f0cdd2ec37cc830053f7bc47fdfb2b2990ff42035"
SECOND = "6946ec4fa8c2e079431a0e09678ad3414d501838a8b4c38587f7e4d75f6d7a1c"
GAP = 16
PARTITIONS = ("vertical", "horizontal", "quadrants")


def blocks(shape, partition, gap=GAP):
    """Withhold one rectangle at a time and a Chebyshev buffer from the screen."""
    c.require(partition in PARTITIONS and type(gap) is int and gap >= 0, "Invalid spatial test")
    h, w = shape
    c.require(h > 1 and w > 1, "Need at least two pixels on both axes")
    y, x = np.ogrid[:h, :w]
    ys = [0, h] if partition == "vertical" else [0, h//2, h]
    xs = [0, w] if partition == "horizontal" else [0, w//2, w]
    for y0, y1 in zip(ys, ys[1:]):
        for x0, x1 in zip(xs, xs[1:]):
            hidden = (y >= y0) & (y < y1) & (x >= x0) & (x < x1)
            fit = (y < y0-gap) | (y >= y1+gap) | (x < x0-gap) | (x >= x1+gap)
            yield hidden, fit


def test_region(mask, first, second, fit):
    """A class must be supported on the visible side in both reader groups."""
    checks = [c.agreement(mask, layer, fit) for layer in (first, second)]
    return bundle.screened(first, second, checks)


def compare(mask, first, second, gap=GAP):
    c.require(mask.ndim == 2 and all(
        v.shape == mask.shape and v.dtype == np.uint8 and np.isin(v, (0, 1, 2, c.UNKNOWN)).all()
        for v in (mask, first, second)), "Invalid spatial control")
    known = mask < c.UNKNOWN
    common = np.where(first == second, first, c.UNKNOWN)
    out = {"agreement_only": c.agreement(mask, common, known)}
    for partition in PARTITIONS:
        m = np.zeros((3, 4), dtype=np.int64)
        for hidden, fit in blocks(mask.shape, partition, gap):
            proposal = test_region(mask, first, second, fit & known)
            m += c.agreement(mask, proposal, hidden & known)
        c.require(m.sum() == known.sum(), "Changed coverage")
        out[partition] = m
    return out


def summarize(rows):
    by_episode = defaultdict(lambda: np.zeros((3, 4), np.int64))
    images, wrong = [], []
    for ident, episode, matrix in rows:
        by_episode[episode] += matrix
        if matrix[:, :3].sum():
            images.append(ident)
            if errors(matrix):
                wrong.append(ident)
    covered = [matrix for matrix in by_episode.values() if matrix[:, :3].sum()]
    full = c.scores(sum(by_episode.values()))
    full.update(images=len(images), images_with_errors=wrong, episodes=len(covered),
                episodes_with_errors=sum(bool(errors(m)) for m in covered),
                error_pixels=sum(errors(m) for m in covered),
                episode_accuracy=(sum(c.scores(m)["accuracy"] for m in covered)/len(covered)
                                  if covered else None))
    return full


def errors(matrix):
    return int(matrix[:, :3].sum() - np.trace(matrix))


def run(audit, work, history):
    from ml.eval.coc_label_audit import _read_asset
    from ml.eval.coc_prevalence import load_masks, MASKS_SHA
    from ml.train.coc_folds import roster

    packet = audit / "viewer"
    items, ordered = c.queue(packet, audit / "priority.csv", 50)
    ordered = {row["public_id"]: row for row in ordered[:50]}
    paired = work / "temporal"
    _, pairs = bundle.context(history, items, list(ordered.values()), paired)
    a, first, stamp_a = bundle.annotations(work, items, packet, FIRST)
    b, second, stamp_b = bundle.annotations(paired, items, packet, SECOND)
    human = (audit / "human").resolve()
    catalog = {s["sample_id"]: s for s in roster(human)[0]}
    footprints = load_masks(audit / "geometry_masks.npz")
    groups, detail = defaultdict(list), {}
    for code, item in items.items():
        ident = item["id"]
        row = ordered[ident]
        info = catalog[row["name"]]
        c.require(info["split"] == "train" and info["split_group"] == row["episode"]
                  and info["image_sha256"] == item["sha256"], "Wrong development capture")
        data = _read_asset(human, info, "mask")
        truth = np.array(Image.open(io.BytesIO(data)))
        active = footprints[pairs[code]["mask"]].numpy().repeat(4, 0).repeat(4, 1)
        allowed = c.allowed_mask(item)
        c.require(active.dtype == bool and truth.shape == active.shape == allowed.shape
                  and np.all(~allowed | (active & (truth == c.UNKNOWN)))
                  and np.count_nonzero(active & (truth == c.UNKNOWN) & ~allowed) == item["held"],
                  "Changed footprint or locked area")
        truth[~active] = c.UNKNOWN
        one, two = first[ident]["consensus"], second[ident]["consensus"]
        for layer, receipt in ((one, a), (two, b)):
            check = c.agreement(truth, layer, active).tolist()
            c.require(check == receipt["check"]["per_image"][ident]["consensus"]["confusion"],
                      "Published-pixel control changed")
        matrices = compare(truth, one, two)
        for method, matrix in matrices.items():
            groups[method].append((ident, row["episode"], matrix))
        screened = test_region(truth, one, two, active)
        detail[ident] = dict(episode=row["episode"], source=info["image_sha256"],
                             producer=c.digest(data), offered=int(((screened < c.UNKNOWN) & allowed).sum()),
                             results={k: m.tolist() for k, m in matrices.items()})
    c.require(sum(r["offered"] for r in detail.values()) == 242278, "Changed editor policy")
    return dict(dev_only=True, training_approved=False, runtime_eligible=False, spatial_gap=GAP,
                code=c.digest(Path(__file__).read_bytes()), order=c.ORDER, geometry=MASKS_SHA,
                first=stamp_a, paired=stamp_b, history=bundle.MANIFEST_SHA,
                summary={k: summarize(v) for k, v in groups.items()}, detail=detail)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    for key in ("audit", "work", "history", "out"):
        args.add_argument("--" + key, type=Path, required=True)
    options = vars(args.parse_args())
    output = options.pop("out")
    c.save(output, run(**options))
