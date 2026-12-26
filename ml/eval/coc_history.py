"""Rebuild the E7 predecessor bundle from the indexed public image release."""
from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile

from ml.coc.calibration_split import calibration_split
from ml.coc.data import asset
from ml.data_pipeline.lenghu_bulk_dataset import read_member
from ml.eval.coc_e4 import SPLIT_SHA
from ml.train.coc_temporal import preceding


MANIFEST_SHA = "ca55642d41c5da8d2d5bbc64a52cdb2b0c9fc0d19fc9e083c0c7ba04fafb0b40"


def encode(data):
    return (json.dumps(data, indent=2, sort_keys=True) + "\n").encode()


def targets(human):
    split = calibration_split(human)
    if hashlib.sha256(encode(split)).hexdigest() != SPLIT_SHA:
        raise ValueError("Expected the E4 public records and split")
    fit = set(split["samples"]["fit"])
    fitting_groups = set(split["episodes"]["fit"])
    validation = set()
    dates = {}
    for line in (human / "records.jsonl").read_text().splitlines():
        r = json.loads(line)
        name = r["sample_id"]
        role = r["split"]
        if role == "train":
            # An ineligible row can share a fitting date without being a target.
            role = "fit" if r["split_group"] in fitting_groups else "reserved"
        if dates.setdefault(name[:10], role) != role:
            raise ValueError("A source date crosses split boundaries")
        if role == "validation":
            validation.add(name)
    if len(fit) != 645 or len(validation) != 150:
        raise ValueError("Expected the frozen fit and validation sets")
    return sorted(fit | validation)


def extract(index, bulk, names, folder, images=None):
    """Use original TAR offsets or an existing cache of the exact JPEG members."""
    entries = {}
    (folder / "images").mkdir()
    for name in names:
        pair = preceding(index, name)
        if pair is None:
            entries[name] = None
            continue
        previous, seconds, mask_id = pair
        record = index.execute("SELECT tar, offset, bytes FROM members WHERE kind='image' AND source_id=?",
                               (previous,)).fetchone()
        filename = previous+".jpg"
        if images is None:
            tar = asset(bulk, record[0])
            raw = read_member(bulk, dict(tar=tar, offset=record[1], bytes=record[2]))
        else:
            raw = asset(images, filename).read_bytes()
            if len(raw) != record[2]:
                raise ValueError("History image size differs from the TAR index")
        entries[name] = dict(previous_id=previous, seconds=seconds, mask_id=mask_id,
                             sha256=hashlib.sha256(raw).hexdigest())
        (folder / "images" / filename).write_bytes(raw)
    return encode(entries)


def prepare(human, bulk, out, images=None):
    names = targets(human)
    db = (bulk / "pairs.sqlite3").resolve(strict=True).as_uri()+"?mode=ro&immutable=1"
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as work:
        folder = Path(work) / "bundle"
        folder.mkdir()
        with closing(sqlite3.connect(db, uri=True)) as index:
            raw = extract(index, bulk, names, folder, images)
        if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA:
            raise ValueError("Prior exposure bundle differs from E7")
        (folder / "manifest.json").write_bytes(raw)
        folder.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("human", "bulk", "out"):
        parser.add_argument("--"+option, type=Path, required=True)
    parser.add_argument("--images", type=Path, help="Pre-extracted original JPEGs named <sample_id>.jpg")
    prepare(**vars(parser.parse_args()))
