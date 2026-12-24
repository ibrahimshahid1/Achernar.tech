"""Audit development labels in the frozen Lenghu human adapter.

Only train and validation rows are analyzed. The frozen index routes records
to splits and no final-test image, mask or annotation is opened. The reported
512-pixel source is the release's processed crop, not camera RAW.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, __version__ as pillow_version

from ml.coc import CLASS_NAMES, IGNORE_INDEX
from ml.data_pipeline.import_public_cloud import CLASS_MAP, LABEL_ALIASES, rasterize_annotation
from ml.data_pipeline.public_common import sha256_file
from ml.eval.cloud_segmentation_metrics import confusion_metrics

SPLITS = ("train", "validation")
NATIVE = 512
RESIZED = 128
GRID = 8
CLASSES = (*CLASS_NAMES, "ignore")
CODES = (0, 1, 2, IGNORE_INDEX)
CONTAMINATION = CLASS_NAMES.index("contamination")
RADIAL_EDGES = (0.0, 0.25, 0.50, 0.75, 1.0, 1.42)
NEAR_BLACK = 3
ERA_START = "2023-09-27-18-09-48"
# New-astrometry starts in the release paper's Tables 3–4 and Appendix D, Figure 6.
SOURCE_PERIODS = (
    "2018-05-01-00-02-44", "2018-09-27-19-19-49", "2019-04-24-15-39-36",
    "2019-06-26-18-23-18", "2019-07-05-11-59-14", ERA_START,
)
FAILURE_EPISODES = ("lenghu-episode:2019-12-19", "lenghu-episode:2024-07-14")
PAPER = "https://arxiv.org/html/2603.16429v1"
CARD = "https://huggingface.co/datasets/ruiyicheng/LenghuSky-8"


def _divide(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def _load_records(root):
    manifest = json.loads((root / "manifest.json").read_text())
    expected = dict(zip(map(str, CODES), CLASSES, strict=True))
    if (manifest["dataset_id"] != "lenghu_sky8_human" or manifest["task"] != "cloud_segmentation"
            or manifest["contract"]["classes"] != expected or manifest["records"] != "records.jsonl"):
        raise ValueError("Unexpected Lenghu adapter or class ontology")
    rows = []
    seen_ids, split_keys = set(), {}
    with (root / "records.jsonl").open() as index:
        for line in index:
            row = json.loads(line)
            split = row["split"]
            if split == "test":
                continue
            if split not in SPLITS:
                raise ValueError("Unexpected development split")
            sample = row["sample_id"]
            timestamp = row["source_timestamp"].replace("T", "-").replace(":", "-")
            era = "before_geometry_change" if sample < ERA_START else "after_geometry_change"
            if (sample in seen_ids or sample != timestamp or row["camera_era"] != era
                    or row["source_id"] != "LenghuSky-8/human" or row["label_type"] != "human_partial_regions"
                    or row["transparency_label"] is not None or row["five_class_label"] is not None):
                raise ValueError(f"Unexpected development metadata for {sample}")
            seen_ids.add(sample)
            for field in ("split_group", "ancestor", "rgb_sha256"):
                key = (field, row[field])
                if split_keys.setdefault(key, split) != split:
                    raise ValueError(f"{field} crosses train and validation")
            rows.append(row)
    if Counter(row["split"] for row in rows) != {split: manifest["split_counts"][split] for split in SPLITS}:
        raise ValueError("Incomplete train or validation split")
    return sorted(rows, key=lambda row: row["sample_id"])


def _read_asset(root, record, field):
    folder, extension, checksum = {
        "image": ("images", "png", "image_sha256"),
        "mask": ("masks", "png", "mask_sha256"),
        "annotation": ("annotations", "json", "source_annotation_sha256"),
    }[field]
    expected = f"{folder}/{record['sample_id']}.{extension}"
    path = root / expected
    if record[field] != expected or path.resolve() != path:
        raise ValueError(f"Unexpected {field} path in development index: {expected}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != record[checksum]:
        raise ValueError(f"Development {field} digest mismatch: {expected}")
    return data


def _contamination_geometry(annotation, mask):
    """Audit polygon layers before the adapter collapses conflicts to ignore."""
    recomputed, events, conflict_pixels = rasterize_annotation(annotation)
    if not np.array_equal(mask, recomputed):
        raise ValueError("The source polygons do not reproduce the native mask")
    rejected = {event["shape_index"] for event in events
                if event["action"] in ("open_shape_ignored", "invalid_polygon_ignored")}
    bits = np.zeros(mask.shape, dtype=np.uint8)
    for index, shape in enumerate(annotation["shapes"]):
        if index in rejected:
            continue
        label = LABEL_ALIASES.get(shape["label"], shape["label"])
        region = Image.new("L", (NATIVE, NATIVE), 0)
        ImageDraw.Draw(region).polygon([tuple(point) for point in shape["points"]],
                                      fill=1 << CLASS_MAP[label])
        bits |= np.asarray(region, dtype=np.uint8)
    observed = np.bincount(bits.ravel(), minlength=8)
    if int(observed[[3, 5, 6, 7]].sum()) != conflict_pixels:
        raise ValueError("Independent polygon overlap disagrees with the adapter")
    combinations = {
        "+".join(name for label, name in enumerate(CLASS_NAMES) if bitmask & (1 << label)) or "unannotated":
        int(count)
        for bitmask, count in enumerate(observed)
    }
    flags = Counter(flag for shape in annotation["shapes"] for flag, value in (shape.get("flags") or {}).items()
                    if value)
    return {
        "events": events, "conflict_pixels": conflict_pixels, "polygon_combinations": combinations,
        "shape_labels": dict(Counter(shape["label"] for shape in annotation["shapes"])),
        "shape_types": dict(Counter(shape.get("shape_type", "polygon") for shape in annotation["shapes"])),
        "truthy_image_flags": sorted(flag for flag, value in (annotation.get("flags") or {}).items() if value),
        "truthy_shape_flags": dict(flags),
        "shapes_with_description": sum(bool(shape.get("description")) for shape in annotation["shapes"]),
        "shapes_with_group": sum(shape.get("group_id") is not None for shape in annotation["shapes"]),
        "shapes_with_embedded_mask": sum(shape.get("mask") is not None for shape in annotation["shapes"]),
    }


@lru_cache(maxsize=2)
def _spatial_bins(size):
    axis = (np.arange(size) + 0.5) / (size / 2) - 1
    y, x = np.meshgrid(axis, axis, indexing="ij")
    radius = np.hypot(x, y)
    radial = np.searchsorted(RADIAL_EDGES[1:], radius, side="right")
    grid = ((y + 1) * (GRID / 2)).astype(int) * GRID + ((x + 1) * (GRID / 2)).astype(int)
    return radial, grid


def _counts_by_bin(labels, bins, n):
    flat = bins.ravel() * len(CLASSES) + labels.ravel()
    return np.bincount(flat, minlength=n * len(CLASSES)).reshape(n, len(CLASSES))


def _mask_scale(mask, size=RESIZED):
    """Replicate the trainer's nearest-neighbor labels and audit block aliasing."""
    if mask.shape != (NATIVE, NATIVE) or any(int(x) not in CODES for x in np.unique(mask)):
        raise ValueError("Unexpected native mask shape or class code")
    scaled = np.asarray(Image.fromarray(mask).resize((size, size), Image.Resampling.NEAREST))
    expanded = np.asarray(Image.fromarray(scaled).resize((NATIVE, NATIVE), Image.Resampling.NEAREST))
    matches = mask == expanded
    counts = {
        "native": np.array([(mask == code).sum() for code in CODES]),
        "resized": np.array([(scaled == code).sum() for code in CODES]),
        "expanded_matching_native": np.array([((mask == code) & matches).sum() for code in CODES]),
    }
    return scaled, counts


def _count_pixels(mask):
    size = len(mask)
    labels = np.where(mask == IGNORE_INDEX, len(CLASS_NAMES), mask)
    radial, grid = _spatial_bins(size)
    return {
        "radial": _counts_by_bin(labels, radial, len(RADIAL_EDGES) - 1),
        "grid": _counts_by_bin(labels, grid, GRID * GRID).reshape(GRID, GRID, len(CLASSES)),
    }


def _scene(root, row):
    source = json.loads(_read_asset(root, row, "annotation"))
    with Image.open(io.BytesIO(_read_asset(root, row, "mask"))) as handle:
        if handle.mode != "L":
            raise ValueError(f"Unexpected native mask mode for {row['sample_id']}")
        mask = np.array(handle)
    resized, area = _mask_scale(mask)
    base = _contamination_geometry(source, mask)
    if (base["events"] != row["annotation_events"] or base["conflict_pixels"] != row["conflict_pixels_ignored"]
            or dict(zip(map(str, CODES), map(int, area["native"]), strict=True)) != row["pixel_counts"]
            or bool(area["native"][:3].sum()) != row["training_eligible"]):
        raise ValueError(f"Label ledger or eligibility mismatch: {row['sample_id']}")
    embedded = base64.b64decode(source["imageData"], validate=True)
    if hashlib.sha256(embedded).hexdigest() != row["source_embedded_image_sha256"]:
        raise ValueError(f"Embedded RGB digest mismatch: {row['sample_id']}")
    with Image.open(io.BytesIO(embedded)) as original, Image.open(io.BytesIO(_read_asset(root, row, "image"))) as staged:
        rgb = np.asarray(staged.convert("RGB"))
        if (rgb.shape != (NATIVE, NATIVE, 3) or hashlib.sha256(rgb.tobytes()).hexdigest() != row["rgb_sha256"]
                or not np.array_equal(rgb, np.asarray(original.convert("RGB")))):
            raise ValueError(f"Adapted RGB differs from the source annotation: {row['sample_id']}")

    # Count observed image brightness. A clipped black pixel is not an optical ROI.
    near_black = rgb.max(axis=-1) <= NEAR_BLACK
    _, native_grid = _spatial_bins(NATIVE)
    black_grid = np.bincount(native_grid[near_black], minlength=GRID * GRID).reshape(GRID, GRID)
    sample = row["sample_id"]
    period = next((date for date in reversed(SOURCE_PERIODS) if date <= sample), "before_first_published_start")
    return {
        "id": sample, "split": row["split"], "era": row["camera_era"], "episode": row["split_group"],
        "paper_calibration_start_bin": period, "training_eligible": row["training_eligible"],
        "area": area, "annotation": base, "native": _count_pixels(mask), "resized": _count_pixels(resized),
        "native_near_black_grid": black_grid,
    }


def _labeled_sums(rows, size):
    counts = np.sum([row["area"][size] for row in rows], axis=0)
    return dict(zip(CLASSES, map(int, counts), strict=True))


def _summary(rows):
    def sum_counter(key):
        counter = Counter()
        for row in rows:
            counter.update(row["annotation"][key])
        return dict(counter)

    native = _labeled_sums(rows, "native")
    resized = _labeled_sums(rows, "resized")
    matches = _labeled_sums(rows, "expanded_matching_native")
    shrink = (NATIVE // RESIZED) ** 2
    native_annotated = sum(native[name] for name in CLASS_NAMES)
    resized_annotated = sum(resized[name] for name in CLASS_NAMES)
    annotation = {key: sum_counter(key) for key in
                  ("polygon_combinations", "shape_labels", "shape_types", "truthy_shape_flags")}
    annotation.update(
        events_by_action=dict(Counter(event["action"] for row in rows for event in row["annotation"]["events"])),
        conflict_pixels=sum(row["annotation"]["conflict_pixels"] for row in rows),
        images_with_conflicts=sum(row["annotation"]["conflict_pixels"] > 0 for row in rows),
        images_with_annotation_events=sum(bool(row["annotation"]["events"]) for row in rows),
        images_with_truthy_flags=sum(bool(row["annotation"]["truthy_image_flags"]) for row in rows),
    )
    annotation.update(
        {key: sum(row["annotation"][key] for row in rows)
         for key in ("shapes_with_description", "shapes_with_group", "shapes_with_embedded_mask")}
    )
    return {
        "images": len(rows), "episodes": len({row["episode"] for row in rows}),
        "native_counts": native, "resized_counts": resized,
        "annotated_fraction": {"native": _divide(native_annotated, sum(native.values())),
                               "resized": _divide(resized_annotated, sum(resized.values()))},
        "resized_contamination_fraction_of_labeled_pixels": _divide(resized["contamination"], resized_annotated),
        "images_with_native_class": {name: sum(int(row["area"]["native"][i] > 0) for row in rows)
                                     for i, name in enumerate(CLASS_NAMES)},
        "episodes_with_resized_class": {
            name: len({row["episode"] for row in rows if row["area"]["resized"][i] > 0})
            for i, name in enumerate(CLASS_NAMES)
        },
        "images_losing_class_at_resize": {
            name: sum(int(row["area"]["native"][i] > 0 and row["area"]["resized"][i] == 0) for row in rows)
            for i, name in enumerate(CLASS_NAMES)
        },
        "upsampled_nearest_native_pixel_recovery": {name: _divide(matches[name], native[name]) for name in CLASSES},
        "nearest_area_ratio_resized_scaled_to_native": {
            name: _divide(resized[name] * shrink, native[name]) for name in CLASSES
        },
        "annotation": annotation,
        "spatial_counts": {size: {coord: np.sum([row[size][coord] for row in rows], axis=0).tolist()
                                    for coord in ("radial", "grid")} for size in ("native", "resized")},
        "native_near_black_grid": np.sum([row["native_near_black_grid"] for row in rows], axis=0).tolist(),
    }


def _position_prior(train_counts, validation_counts):
    """Fit only annotated train counts. Evaluate identical validation positions."""
    train = train_counts.reshape(-1, len(CLASSES))[:, :len(CLASS_NAMES)]
    valid = validation_counts.reshape(-1, len(CLASSES))[:, :len(CLASS_NAMES)]
    totals = train.sum(axis=0)
    if totals.sum() == 0:
        raise ValueError("A position prior needs annotated training pixels")
    support = train.sum(axis=-1)
    unsupported = support == 0
    majority = totals.argmax()
    pred = np.where(unsupported, majority, train.argmax(axis=-1))
    confusion = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    for label in range(len(CLASS_NAMES)):
        confusion[:, label] = valid[pred == label].sum(axis=0)
    rates = np.divide(train[:, CONTAMINATION], support,
                      out=np.full(len(train), totals[CONTAMINATION] / totals.sum()), where=~unsupported)
    positive, total = valid[:, CONTAMINATION], valid.sum(axis=-1)
    ap = None
    if positive.sum():
        # Exact score ties form one ranking block, including any fallback cells.
        ap, seen, true_positive = 0.0, 0, 0
        for score in np.unique(rates)[::-1]:
            group = rates == score
            hits = int(positive[group].sum())
            seen += int(total[group].sum())
            true_positive += hits
            if seen:
                ap += hits / positive.sum() * (true_positive / seen)
    return {
        "metrics": confusion_metrics(confusion),
        "contamination_average_precision": float(ap) if ap is not None else None,
        "validation_pixels_at_unsupported_training_positions": int(total[unsupported].sum()),
    }


def _position_analysis(train, validation):
    train_grid = np.array(train["spatial_counts"]["resized"]["grid"])
    valid_grid = np.array(validation["spatial_counts"]["resized"]["grid"])
    rotated = [np.rot90(train_grid, turns, axes=(0, 1)) for turns in range(4)]
    d4 = sum(grid + grid[:, ::-1] for grid in rotated)
    priors = {
        "global": (train_grid.sum(axis=(0, 1)), valid_grid.sum(axis=(0, 1))),
        "radial": tuple(np.array(summary["spatial_counts"]["resized"]["radial"]) for summary in (train, validation)),
        "grid": (train_grid, valid_grid), "grid_with_uniform_D4": (d4, valid_grid),
    }
    return {name: _position_prior(train_counts, valid_counts)
            for name, (train_counts, valid_counts) in priors.items()}


def _grouped(rows, *fields):
    groups = defaultdict(list)
    for row in rows:
        key = "/".join(row[field] for field in fields)
        groups[key].append(row)
    return {key: _summary(group) for key, group in sorted(groups.items())}


def _verify_reference(reference_path, digests, rows):
    reference = json.loads(reference_path.read_text())
    dataset = reference["dataset"]
    if (dataset["records_sha256"] != digests["records_sha256"]
            or dataset["manifest_sha256"] != digests["manifest_sha256"] or reference["config"]["size"] != RESIZED
            or reference["final_test_used"] is not False):
        raise ValueError("Reference trial uses other input provenance")
    training = [row for row in rows if row["split"] == "train" and row["training_eligible"]]
    validation = [row for row in rows if row["split"] == "validation"]
    if (reference["training_images"] != len(training) or reference["validation_images"] != len(validation)
            or reference["training_pixel_counts"] != np.sum([row["area"]["resized"][:3] for row in training], axis=0).tolist()):
        raise ValueError("Development population differs from the E1 run report")

    def verify_counts(members, expected):
        counts = _labeled_sums(members, "resized")
        if (len(members) != expected["image_count"] or counts["ignore"] != expected["ignored_pixel_count"]
                or any(counts[name] != expected["per_class"][name]["support"] for name in CLASS_NAMES)):
            raise ValueError("Frozen E1 validation class support mismatch")

    metrics = reference["baseline"]["metrics"]
    verify_counts(validation, metrics["overall"])
    for field, partition in (("episode", "by_episode"), ("era", "by_camera_era")):
        keys = {row[field] for row in validation}
        if keys != metrics[partition].keys():
            raise ValueError("Frozen E1 validation strata mismatch")
        for key in keys:
            verify_counts([row for row in validation if row[field] == key], metrics[partition][key])
    return sha256_file(reference_path)


def audit(root, reference_run=None):
    root = Path(root).resolve()
    index = _load_records(root)
    rows = [_scene(root, row) for row in index]
    training = [row for row in rows if row["split"] == "train" and row["training_eligible"]]
    validation = [row for row in rows if row["split"] == "validation"]
    model_rows = training + validation
    split = _grouped(model_rows, "split")
    era = _grouped(model_rows, "split", "era")
    by_episode = _grouped(model_rows, "split", "episode")
    digests = {"manifest_sha256": sha256_file(root / "manifest.json"),
               "records_sha256": sha256_file(root / "records.jsonl")}
    comparison = {"pooled_train_to_pooled_validation": _position_analysis(split["train"], split["validation"])}
    for camera_era in sorted({row["era"] for row in validation}):
        if "train/" + camera_era in era:
            comparison[camera_era] = _position_analysis(era["train/" + camera_era], era["validation/" + camera_era])
    return {
        "status": "completed_development_label_audit", "final_test_used": False,
        "source": {"paper": PAPER, "dataset_card": CARD, "index_and_manifest": digests,
                   "source_annotation_guidance": PAPER + "#A3",
                   "source_background_periods": PAPER + "#S3.T3",
                   "source_calibration_periods": [PAPER + "#S3.T4", PAPER + "#A4.F6"],
                   "reference_run_sha256": _verify_reference(Path(reference_run), digests, rows) if reference_run else None,
                   "audit_code_sha256": sha256_file(__file__),
                   "adapter_code_sha256": sha256_file(Path(__file__).parents[1] / "data_pipeline/import_public_cloud.py"),
                   "numpy": np.__version__, "pillow": pillow_version},
        "scope": {
            "class_order": CLASSES, "source_size": NATIVE, "trainer_size": RESIZED,
            "radial_edges_in_half_widths_from_image_center": RADIAL_EDGES,
            "grid_yx_dimensions": [GRID, GRID], "image_near_black_max_rgb": NEAR_BLACK,
            "era_cutover_filename": ERA_START, "published_calibration_starts": SOURCE_PERIODS,
            "geometry": "Image-plane coordinates of released square crops. No alt-az or hardware serial assignment.",
            "calibration_timestamp_bins": "Latest published calibration start on or before the source filename. No calibration index join.",
            "annotation": "Positive partial regions. Outside polygons and class overlaps are ignored.",
            "position_prior": "Fitted using train counts and evaluated on annotated validation pixels.",
            "no_final_test_assets": True,
        },
        "audited_records": dict(Counter(row["split"] for row in rows)),
        "excluded_ineligible_training_ids": [row["id"] for row in rows if row["split"] == "train"
                                             and not row["training_eligible"]],
        "by_split": split, "by_split_and_adapter_era": era,
        "by_split_and_published_calibration_start": _grouped(model_rows, "split", "paper_calibration_start_bin"),
        "by_split_and_episode": by_episode,
        "flagged_validation_episodes": {episode: "present" if "validation/" + episode in by_episode else "missing"
                                        for episode in FAILURE_EPISODES},
        "validation_position_priors": comparison,
        "image_receipts": [
            {"id": row["id"], "split": row["split"], "episode": row["episode"], "era": row["era"],
             "paper_calibration_start_bin": row["paper_calibration_start_bin"],
             "training_eligible": row["training_eligible"],
             "counts": {name: vector.tolist() for name, vector in row["area"].items()},
             "native_radial_counts": row["native"]["radial"].tolist(),
             "resized_radial_counts": row["resized"]["radial"].tolist(),
             "annotation": row["annotation"],
             "image_sha256": record["image_sha256"], "mask_sha256": record["mask_sha256"],
             "source_annotation_sha256": record["source_annotation_sha256"]}
            for row, record in zip(rows, index, strict=True)
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("human_root", type=Path)
    parser.add_argument("--reference-run", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.human_root, args.reference_run), allow_nan=False, sort_keys=True))
