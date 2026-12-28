"""Make anonymous reader inputs for the 248-image public development review.

Only a fixed subset of already published pixels is visible. One quadrant
per observing episode plus its buffer is concealed from every reader.
Use the same geometry and predecessor identities as the baseline study.
"""
from __future__ import annotations

import argparse
import io
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from ml.eval import coc_campaign as c, coc_review_bundle as bundle
from ml.eval.coc_review_spatial import blocks, GAP


def partition(episode):
    c.require(isinstance(episode, str) and episode.startswith("lenghu-episode:"), "Unknown survey episode")
    index = int(c.digest(("review-quadrant-v1/" + episode).encode())[:8], 16) % 4
    return list(blocks((c.SIZE, c.SIZE), "quadrants", GAP))[index]


def references(audit, history):
    """Read only the frozen training queue. Check every source and upstream link."""
    from ml.eval.coc_label_audit import _read_asset
    from ml.eval.coc_prevalence import load_masks
    from ml.train.coc_folds import roster

    packet = audit / "viewer"
    items, ordered = c.queue(packet, audit / "priority.csv", 248)
    ref = {r["public_id"]: r for r in ordered}
    human = (audit / "human").resolve()
    catalog = {s["sample_id"]: s for s in roster(human)[0]}
    regions = load_masks(audit / "geometry_masks.npz")
    past = (history / "manifest.json").read_bytes()
    c.require(c.digest(past) == bundle.MANIFEST_SHA, "History changed")
    past = c.load_json(past)
    for number, item in items.items():
        image, allowed = c.source(packet, item)
        row = ref[item["id"]]
        name, episode = row["name"], row["episode"]
        info = catalog[name]
        c.require(info["split"] == "train" and info["split_group"] == episode
                  and info["image_sha256"] == item["sha256"], "Wrong development capture")
        record = past[name]
        c.require(record is not None, "Missing prior capture")
        prior = (history / "images" / (record["previous_id"] + ".jpg")).read_bytes()
        elapsed = bundle.link(name, record, prior)
        mask = _read_asset(human, info, "mask")
        truth = np.array(Image.open(io.BytesIO(mask)))
        active = regions[record["mask_id"]].numpy().repeat(4, 0).repeat(4, 1)
        c.require(truth.dtype == np.uint8 and np.isin(truth, [0, 1, 2, c.UNKNOWN]).all()
                  and truth.shape == active.shape == allowed.shape and active.dtype == bool
                  and np.all(~allowed | (active & (truth == c.UNKNOWN)))
                  and np.count_nonzero(active & (truth == c.UNKNOWN) & ~allowed) == item["held"],
                  "Source mask or camera footprint changed")
        truth[~active] = c.UNKNOWN
        hidden, fit = partition(episode)
        yield number, item, row, image, prior, elapsed, truth, active, allowed, hidden, fit


def prepare(audit, history, output):
    output.mkdir(exist_ok=False)
    public = output / "readers"
    for name in ("current", "previous", "anchors"):
        (public / name).mkdir(parents=True)
    lookup, cohorts, days = {}, defaultdict(list), defaultdict(list)
    for n, item, row, image, prior, elapsed, truth, active, allowed, hidden, fit in references(audit, history):
        episode = row["episode"]
        rank = int(row["rank"])
        days[episode].append(n)
        cohorts["pilot" if rank <= 50 else "additional"].append(n)
        anchors = c.encode(truth, fit & active)
        c.require(all(np.all(~hidden.ravel()[i:i+length]) for i, length, _ in anchors),
                  "Sealed area leaked")
        current_file = public / "current" / (n + ".png")
        prior_file = public / "previous" / (n + ".jpg")
        anchor_file = public / "anchors" / (n + ".json")
        current_file.write_bytes(image)
        prior_file.write_bytes(prior)
        c.save(anchor_file, dict(seconds=elapsed, labels=anchors, active=c.encode(np.zeros_like(truth), active)))
        lookup[n] = dict(key=item["key"], id=item["id"], episode=episode, rank=rank,
                         current=c.digest(image), previous=c.digest(prior), seconds=elapsed,
                         anchors=c.digest(anchor_file.read_bytes()), geometry=c.digest(active.tobytes()),
                         truth=c.digest(truth.tobytes()), test=int(np.sum(hidden & (truth < 3))),
                         exposed=int(np.sum(fit & (truth < 3))), eligible=int(allowed.sum()))
    c.require(len(cohorts["pilot"]) == 50 and len(cohorts["additional"]) == 198, "Different cohort")
    # Readers get no rank, source date, outcome, or model scores.
    c.save(public/"same-day.json", {n: [k for k in group if k != n] for group in days.values() for n in group})
    c.save(output/"inputs.json", dict(
        dev_only=True, training_approved=False, runtime_eligible=False, final_test_used=False,
        schema="public-anchored-review-v1", archive=lookup, order=c.ORDER, revision=c.REVISION,
        history=bundle.MANIFEST_SHA, gap=GAP, cohorts=cohorts,
        days=c.digest((public/"same-day.json").read_bytes()), source=c.digest(Path(__file__).read_bytes())))
    print(c.digest((output/"inputs.json").read_bytes()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("audit", "history", "output"):
        cli.add_argument("--"+field, type=Path, required=True)
    prepare(**vars(cli.parse_args()))
