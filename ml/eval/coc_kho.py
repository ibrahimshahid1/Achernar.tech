"""Offline external inference on the checksum-pinned KHOnet2026 classified image TAR."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile
from time import monotonic

import torch

from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_external as external

TAR_SHA = "d0c8db6f4dfdeacb62b13977d6274ef7576cfa928d9625460bd04c5a95b43a57"
INDEX_SHA = "95242c34065473dd8d14e5c0b111773456c04c2bea2e6dca0a780401df1e20bb"
ARCHIVE = "classification_ground_truth.tar"
INDEX = "kho_index.csv"
SKIP = {"LYR-Sony-20190101_111200.jpg", "LYR-Sony-20210121_060349.jpg"}


def roster(root):
    if sha256_file(root / INDEX) != INDEX_SHA:
        raise ValueError("KHOnet index changed")
    with (root / INDEX).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    keep = {r["source_filename"]: r for r in rows if r["review_status"] == "whole_image_label_only"}
    if (len(rows) != 26967 or len(keep) != 26963 or SKIP.intersection(keep)
            or len({r["sha256"] for r in keep.values()}) != len(keep)):
        raise ValueError("Unexpected KHOnet roster")
    return keep


def frames(path, records):
    """Stream JPEGs without extracting archive paths. Never infer temporal order from the labels."""
    if sha256_file(path) != TAR_SHA:
        raise ValueError("KHOnet archive changed")
    pending = set(records)
    with tarfile.open(path, "r|") as stream:
        for member in stream:
            name = PurePosixPath(member.name)
            if not member.isfile() or name.suffix != ".jpg" or name.name in SKIP:
                continue
            if name.name not in pending:
                raise ValueError("Repeated or unexpected KHOnet photograph")
            pending.remove(name.name)
            raw = stream.extractfile(member).read()
            record = records[name.name]
            if (hashlib.sha256(raw).hexdigest() != record["sha256"]
                    or name.parent.name != record["class_in_tar"]):
                raise ValueError("Wrong KHOnet image or class")
            yield name.name, external.decode(raw, (480, 480), "JPEG")
    if pending:
        raise ValueError("Incomplete KHOnet archive")


@torch.inference_mode()
def run(archive, legacy, seed, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model, heads, identity = external.load(legacy, seed)
    records = roster(archive)
    out.mkdir(parents=True, exist_ok=False)
    start = monotonic()
    path = out / "counts.jsonl"
    with path.open("x") as sink:
        for n, (name, image) in enumerate(frames(archive / ARCHIVE, records), 1):
            original, corrected = external.current(model, heads, image[None])
            apertures = external.counts(original[0], current=corrected[0])
            sink.write(json.dumps(dict(id=name, apertures=apertures), separators=(",", ":")) + "\n")
            if n % 500 == 0 or n == 1:
                sink.flush()
                print(seed, n, round(monotonic()-start, 2), flush=True)
    receipt = dict(model=identity, images=len(records), archive=TAR_SHA, index=INDEX_SHA,
                   counts=sha256_file(path), code=sha256_file(Path(__file__)),
                   common=sha256_file(Path(external.__file__)), torch=torch.__version__,
                   primary_radius=external.PRIMARY, runtime_eligible=False,
                   temporal_input=False, final_test_used=False)
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("complete", seed, len(records), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, required=True)
    cli.add_argument("--legacy", type=Path, required=True)
    cli.add_argument("--seed", type=int, required=True, choices=external.TRIALS)
    cli.add_argument("--out", type=Path, required=True)
    run(**vars(cli.parse_args()))


if __name__ == "__main__":
    main()
