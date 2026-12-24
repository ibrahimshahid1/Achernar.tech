"""Reproducible episode partition for public Lenghu temperature calibration.

No images are read here. Only eligible training rows enter the partition.
The human adapter's validation and final-test assignments remain unchanged.
"""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from ml.data_pipeline.public_common import sha256_file


def partition(training):
    """Stratify episodes by camera era and presence of native contamination."""
    groups = defaultdict(list)
    for row in training:
        if row["split"] != "train" or not row["training_eligible"]:
            raise ValueError("Only eligible training records may enter the calibration partition")
        groups[row["split_group"]].append(row)
    strata = defaultdict(list)
    for group, rows in groups.items():
        eras = {r["camera_era"] for r in rows}
        if len(eras) != 1:
            raise ValueError("A calibration episode spans camera eras")
        key = (eras.pop(), any(r["pixel_counts"]["2"] > 0 for r in rows))
        strata[key].append(group)

    def rank(group):
        return hashlib.sha256(f"lenghu-e4-v1:{group}".encode()).digest()

    reserved = set()
    for members in strata.values():
        quota = round(0.18 * len(members))
        reserved.update(sorted(members, key=rank)[:quota])
    if not groups or not 0.15 <= len(reserved) / len(groups) <= 0.20:
        raise ValueError("Calibration must reserve 15–20% of training episodes")
    return {"fit": sorted(groups.keys() - reserved), "calibration": sorted(reserved)}


def calibration_split(root):
    """Pin both rosters and reject any cross-role leakage in the adapter index."""
    index = Path(root) / "records.jsonl"
    rows = [json.loads(line) for line in index.read_text().splitlines()]
    eligible = [r for r in rows if r["split"] == "train" and r["training_eligible"]]
    groups = partition(eligible)
    roles = {group: role for role, ids in groups.items() for group in ids}
    unique = {}
    images = {"fit": [], "calibration": []}
    for r in rows:
        role = roles.get(r["split_group"], "fit") if r["split"] == "train" else r["split"]
        for field in ("split_group", "sample_id", "ancestor", "rgb_sha256"):
            if unique.setdefault((field, r[field]), role) != role:
                raise ValueError(f"{field} crosses calibration split boundaries")
        if role in images and r["training_eligible"]:
            images[role].append(r["sample_id"])
    return {"design": "lenghu-e4-v1", "records_sha256": sha256_file(index),
            "episodes": groups, "samples": images}
