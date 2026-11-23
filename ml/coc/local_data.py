"""Blinded native-image COC annotation packets and strict local label intake.

Prepare never reads model predictions or creates semantic labels. A person must
draw the independent ROI and partial class mask, then explicitly seal each
review. Existing reviewed R50 images may be development or adaptation training
data; they cannot become an independent validation, calibration or test set.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import html
import io
import json
import math
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

from ml.data_pipeline.public_common import sha256_file

SCHEMA = "coc-local-partial-mask-v1"
ROLES = {"development", "train", "validation", "calibration", "test"}
EXISTING_GROUP = "r50_existing_reviewed_collection_all_v1"


def inventory_optics(row):
    """Keep camera identity separate from optics; never infer telescope from R50."""
    def number(key):
        value = row.get(key)
        return float(value) if value not in (None, "") else None
    kind = row.get("optics_kind") or ("lens" if row.get("lens_model") else "unknown")
    optics = {"kind": kind, "lens_model": row.get("lens_model") or None,
            "focal_length_mm": number("focal_length_mm"),
            "telescope": row.get("telescope") or None,
            "barlow": number("barlow"), "camera_body": row.get("camera_model") or None}
    _validate_optics(optics)
    return optics


def _validate_optics(optics):
    if optics.get("kind") not in {"lens", "fisheye"} or optics.get("telescope") or optics.get("barlow"):
        raise ValueError("COC segmentation local data requires declared lens/fisheye optics; telescope views are unsupported")
    focal = optics.get("focal_length_mm")
    if focal is not None and (isinstance(focal, bool) or not isinstance(focal, (int, float))
                              or not math.isfinite(focal) or focal <= 0):
        raise ValueError("Optics focal length must be positive finite millimeters or unknown")


def _asset(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Local dataset asset escapes its root")
    return path


def _write_records(root, rows):
    (root / "records.jsonl").write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in rows))


def _read(root):
    document = json.loads((root / "dataset.json").read_text())
    if document.get("schema_version") != SCHEMA:
        raise ValueError("Unsupported local annotation schema")
    if sha256_file(root / "inventory.csv") != document["inventory_sha256"]:
        raise ValueError("Frozen source inventory changed")
    rows = [json.loads(line) for line in (root / "records.jsonl").read_text().splitlines()]
    if len(rows) != document["record_count"]:
        raise ValueError("Local annotation population changed")
    inventory = {r["filename"]: r for r in csv.DictReader(io.StringIO((root / "inventory.csv").read_text()))}
    for row in rows:
        original = inventory.get(row["filename"])
        if original is None or any(row[key] != original[source] for key, source in (
                ("original_sha256", "original_sha256"), ("ancestor_id", "ancestor_id"),
                ("image_sha256", "preview_sha256"), ("split_group", "conservative_split_group"))):
            raise ValueError("Local source identity or conservative group differs from frozen inventory")
        if (row["optics"] != inventory_optics(original)
                or row["width"] != int(original["preview_width"])
                or row["height"] != int(original["preview_height"])
                or (original.get("preview_rgb_sha256") and row["rgb_sha256"] != original["preview_rgb_sha256"])):
            raise ValueError("Native geometry, optics or RGB identity differs from frozen inventory")
    return document, rows


def _rank(row, seed):
    return hashlib.sha256(f"{seed}:{row['original_sha256']}".encode()).digest()


def _balanced(rows, count, seed):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row.get(k, "") for k in ("focal_length_mm", "capture_family_proxy", "iso", "exposure_seconds"))].append(row)
    for members in groups.values():
        members.sort(key=lambda r: _rank(r, seed))
    result = []
    while groups and len(result) < count:
        for key in sorted(list(groups)):
            if len(result) == count:
                break
            result.append(groups[key].pop(0))
            if not groups[key]:
                del groups[key]
    return result


def select_review_rows(rows, limit=80, seed=17):
    """Deterministic metadata strata, including invalid challenges, no model map."""
    if limit < 1 or not rows:
        raise ValueError("A nonempty inventory and positive review limit are required")
    if len({r["filename"] for r in rows}) != len(rows):
        raise ValueError("Inventory filenames must be unique")
    limit = min(limit, len(rows))
    invalid = [r for r in rows if r.get("prior_annotation_status", "").startswith("invalid")]
    if len(invalid) > limit:
        raise ValueError("Review limit must include all invalid challenge inputs")
    remaining = [r for r in rows if r not in invalid]
    wanted = limit - len(invalid)
    focal18 = [r for r in remaining if float(r.get("focal_length_mm") or 0) == 18]
    primary = _balanced(focal18, min(len(focal18), math.ceil(wanted / 2)), seed)
    picked = {r["filename"] for r in primary}
    selected = primary + _balanced([r for r in remaining if r["filename"] not in picked], wanted - len(primary), seed)
    return sorted(selected + invalid, key=lambda r: _rank(r, seed))


def prepare_review(inventory, output, limit=80, seed=17):
    root = Path(output)
    if root.exists() and any(root.iterdir()):
        raise ValueError("Use a fresh review packet directory")
    inventory_bytes = Path(inventory).read_bytes()
    source_rows = list(csv.DictReader(io.StringIO(inventory_bytes.decode())))
    selected = select_review_rows(source_rows, limit, seed)
    # Freeze only source identity and capture metadata in the packet. Previous
    # ordinal labels, visual notes and dispositions could bias adjudication.
    permitted = ("filename", "original_sha256", "ancestor_id", "preview_path", "preview_sha256",
                 "preview_rgb_sha256", "preview_width", "preview_height", "conservative_split_group",
                 "capture_family_proxy", "actual_observing_night", "camera_model", "camera_body",
                 "optics_kind", "lens_model", "focal_length_mm", "telescope", "barlow",
                 "render_contract", "iso", "exposure_seconds")
    frozen_stream = io.StringIO()
    writer = csv.DictWriter(frozen_stream, fieldnames=permitted, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(source_rows)
    frozen_inventory = frozen_stream.getvalue().encode()
    # Verify every native preview before creating a packet; originals may be on
    # an unmounted volume. Their inventory hashes are provenance, not reverified.
    for row in selected:
        path = Path(row["preview_path"])
        if sha256_file(path) != row["preview_sha256"]:
            raise ValueError(f"Preview changed: {row['filename']}")
        with Image.open(path) as image:
            if image.mode != "RGB" or list(image.size) != [int(row["preview_width"]), int(row["preview_height"])]:
                raise ValueError("Preview must retain native rendered RGB geometry")
            if image.getexif().get(274, 1) != 1:
                raise ValueError("Apply and record EXIF orientation before review")
            if row.get("preview_rgb_sha256") and hashlib.sha256(image.tobytes()).hexdigest() != row["preview_rgb_sha256"]:
                raise ValueError("Decoded preview pixels changed")
    for part in ("images", "masks", "regions"):
        (root / part).mkdir(parents=True, exist_ok=True)
    (root / "inventory.csv").write_bytes(frozen_inventory)
    records = []
    for index, row in enumerate(selected):
        sample_id = f"review-{index:03d}-{row['original_sha256'][:12]}"
        original = Path(row["preview_path"])
        image_name = f"images/{sample_id}{original.suffix.lower()}"
        mask_name, roi_name = f"masks/{sample_id}.png", f"regions/{sample_id}.png"
        shutil.copyfile(original, root / image_name)
        width, height = int(row["preview_width"]), int(row["preview_height"])
        Image.fromarray(np.full((height, width), 255, np.uint8)).save(root / mask_name)
        Image.fromarray(np.zeros((height, width), np.uint8)).save(root / roi_name)
        with Image.open(root / image_name) as image:
            rgb_hash = hashlib.sha256(image.tobytes()).hexdigest()
        records.append({"sample_id": sample_id, "filename": row["filename"],
            "image": image_name, "image_sha256": row["preview_sha256"], "rgb_sha256": rgb_hash,
            "mask": mask_name, "mask_sha256": None, "roi": roi_name, "roi_sha256": None,
            "width": width, "height": height, "original_sha256": row["original_sha256"],
            "ancestor_id": row["ancestor_id"], "split_group": row["conservative_split_group"],
            "capture_family_proxy": row.get("capture_family_proxy"),
            "existing_reviewed_collection": row["conservative_split_group"] == EXISTING_GROUP,
            "role": "development", "role_frozen_before_adaptation": False,
            "independent_night_id": row.get("actual_observing_night") or None,
            "optics": inventory_optics(row), "camera_body": row.get("camera_model") or None,
            "render_contract": row.get("render_contract") or None,
            "exposure_seconds": row.get("exposure_seconds") or None, "iso": row.get("iso") or None,
            "source_original_reverified": False,
            "review": {"approved": False, "reviewed_by": None, "roi_independent": False,
                       "blinded_to_predictions": False, "disposition": "pending", "reason": None},
            "training_approved": False, "runtime_eligible": False})
    _write_records(root, records)
    document = {"schema_version": SCHEMA, "record_count": len(records),
        "inventory_sha256": hashlib.sha256(frozen_inventory).hexdigest(),
        "source_inventory_sha256": hashlib.sha256(inventory_bytes).hexdigest(), "selection_seed": seed,
        "selection": "metadata-stratified focal length/run/ISO/exposure; all invalid challenges included; no predictions read",
        "ontology": {"0": "sky", "1": "cloud", "2": "contamination", "255": "unknown_or_ignore"},
        "mask_coordinates": "native image pixels; no resizing, stretch or projection",
        "runtime_eligible": False, "probability_calibrated": False,
        "limitations": ["A review packet is not ground truth until explicitly human-adjudicated.",
            "Existing reviewed R50 corpus has no independent held-out nights; development or training only.",
            "Original CR3 hashes are preserved from inventory; this preparation verifies preview bytes only.",
            "A metadata-selected packet does not estimate prevalence or establish transfer accuracy."]}
    (root / "dataset.json").write_text(json.dumps(document, indent=2) + "\n")
    gallery = ["<!doctype html><meta charset='utf-8'><title>COC input-only review</title>",
        "<style>body{background:#171b22;color:#eee;font:16px sans-serif}img{max-width:90vw}section{margin:2em 0}</style>",
        "<h1>Input-only native COC review</h1><p>No model maps or provisional class labels are included. Draw partial labels and an independent ROI at native resolution. Unknown stays 255; no region is preselected.</p>"]
    for record in records:
        gallery.append(f"<section><h2>{html.escape(record['sample_id'])}</h2><p>{html.escape(record['filename'])} | {html.escape(str(record['optics']))}</p><a href='{record['image']}'><img loading='lazy' src='{record['image']}'></a></section>")
    (root / "index.html").write_text("\n".join(gallery))
    (root / "HOW_TO_REVIEW.md").write_text(
        "# Native COC review\n\nInspect index.html without opening model maps. Each image is an unchanged native preview. "
        "Use an image editor that preserves grayscale PNG integer values and native dimensions. "
        "Draw the independent usable-sky region in regions/: 0 outside, 255 (or 1) inside. "
        "Draw partial labels in masks/: sky=0, cloud=1, contamination=2, unknown/ignore=255. "
        "Do not guess uncertain sky/cloud or convert previous ordinal labels. Every labeled pixel must be inside the ROI. "
        "Record thin cloud and contamination subtype in review.reason if useful; these attributes do not alter the three classes.\n\n"
        "After a person reviews an image and its native masks, seal that sample explicitly:\n\n"
        "    python -m ml.coc.local_data seal --root PATH --sample-id ID --reviewed-by NAME --attest-independent-roi --attest-blinded\n\n"
        "To reject an unusable input, leave mask entirely 255 and region entirely 0 and add --reject-reason TEXT. "
        "Sealing records the human attestation and hashes; it never paints labels. Reopen a sealed sample by setting "
        "review.approved=false before editing and resealing.\n\n"
        "All prepared records start as development. Explicitly assigning role=train requires "
        "role_frozen_before_adaptation=true and human approval; this never starts training. Existing R50 images "
        "cannot be validation, calibration or test. Future held-out roles require known independent_night_id "
        "and a role frozen before adaptation. Group, ancestor and pixel duplicates cannot cross roles.\n\n"
        "    python -m ml.coc.local_data verify --root PATH\n\n"
        "Verification requires every record to be adjudicated or explicitly rejected. Preparing this packet "
        "does not establish local accuracy or approve a model. Originals were not opened or changed.\n")
    return document


def _arrays(root, row, verify_labels=True):
    path = _asset(root, row["image"])
    if sha256_file(path) != row["image_sha256"]:
        raise ValueError("Native preview content changed")
    with Image.open(path) as source:
        if source.mode != "RGB" or source.getexif().get(274, 1) != 1:
            raise ValueError("Local input must be rendered RGB with applied orientation")
        image = np.asarray(source).copy()
    shape = (row["height"], row["width"])
    if image.shape != (*shape, 3) or hashlib.sha256(image.tobytes()).hexdigest() != row["rgb_sha256"]:
        raise ValueError("Native preview geometry or RGB pixels changed")
    arrays = []
    for field, allowed in (("mask", [0, 1, 2, 255]), ("roi", [0, 1, 255])):
        path = _asset(root, row[field])
        if verify_labels and sha256_file(path) != row.get(field + "_sha256"):
            raise ValueError(f"Adjudicated {field} hash missing or changed")
        with Image.open(path) as source:
            array = np.asarray(source).copy()
        if array.ndim != 2 or array.shape != shape or array.dtype != np.uint8 or not np.isin(array, allowed).all():
            raise ValueError(f"Local {field} requires native geometry and integer ontology {allowed}")
        arrays.append(array)
    mask, roi = arrays
    if np.any((mask != 255) & (roi == 0)):
        raise ValueError("Annotated pixels must be inside the independent ROI")
    return image, mask, roi > 0


def load_local_dataset(root, roles=None, require_approved=True):
    """Load native uint8 RGB/mask and boolean ROI; validate all roles before filter.

    Returns a list of dicts containing record metadata plus ``image`` [H,W,3],
    ``mask`` [H,W] and ``roi`` [H,W] arrays. Original metadata and relative asset
    paths remain under ``record``; absolute paths are available as ``image_path``,
    ``mask_path`` and ``roi_path``. All global role/leakage metadata is checked,
    but only assets of requested roles are opened. Rejected examples retain empty
    masks/ROI and must not be counted as segmentation ground truth.
    """
    root = Path(root)
    _, rows = _read(root)
    requested = set(roles) if roles is not None else ROLES
    if not requested <= ROLES:
        raise ValueError("Unknown local dataset role")
    seen, group_roles = set(), defaultdict(dict)
    result = []
    for row in rows:
        role = row.get("role")
        if role not in ROLES or row["sample_id"] in seen:
            raise ValueError("Unknown role or duplicate local sample ID")
        seen.add(row["sample_id"])
        existing = row.get("existing_reviewed_collection") is True or row["split_group"] == EXISTING_GROUP
        if existing and role not in {"development", "train"}:
            raise ValueError("Existing reviewed R50 images are development/training only, never an independent holdout")
        if role != "development" and row.get("role_frozen_before_adaptation") is not True:
            raise ValueError("Assign and freeze local roles before adaptation")
        if role in {"validation", "calibration", "test"} and not row.get("independent_night_id"):
            raise ValueError("Independent held-out roles require an identified observing night")
        _validate_optics(row.get("optics", {}))
        if row["ancestor_id"] != "sha256:" + row["original_sha256"]:
            raise ValueError("Local original ancestor identity changed")
        for name, value in (("group", row["split_group"]), ("ancestor", row["ancestor_id"]),
                            ("image", row["image_sha256"]), ("rgb", row["rgb_sha256"]),
                            ("night", row.get("independent_night_id"))):
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError("Nonempty group/ancestor/hash identities required")
            if value is not None and group_roles[name].setdefault(value, role) != role:
                raise ValueError(f"Local {name} crosses dataset roles")
        if role not in requested:
            continue
        review = row.get("review", {})
        if require_approved and (review.get("approved") is not True or not str(review.get("reviewed_by") or "").strip()
                or review.get("roi_independent") is not True or review.get("blinded_to_predictions") is not True):
            raise ValueError("Human approval, reviewer and independent input-first ROI attestation required")
        image, mask, roi = _arrays(root, row, verify_labels=require_approved)
        if require_approved:
            rejected = review.get("disposition") == "rejected"
            if rejected:
                if not str(review.get("reason") or "").strip() or roi.any() or np.any(mask != 255):
                    raise ValueError("Rejected inputs require a reason, empty ROI and all-ignore mask")
            elif review.get("disposition") != "adjudicated" or not roi.any() or not np.any(mask != 255):
                raise ValueError("Adjudicated inputs require a nonempty independent ROI and partial human labels")
        result.append({**row, "record": row, "image": image, "mask": mask, "roi": roi,
                       **{name + "_path": str(_asset(root, row[name])) for name in ("image", "mask", "roi")}})
    return result


def iter_local_samples(root, roles=None):
    yield from load_local_dataset(root, roles=roles)


def seal_review(root, sample_id, reviewed_by, *, independent_roi=False, blinded=False, reject_reason=None):
    """Explicit human attestation only; never invoked by preparation/inference."""
    root = Path(root)
    _, rows = _read(root)
    if not reviewed_by.strip() or not independent_roi or not blinded:
        raise ValueError("A named person must explicitly attest independent ROI and blinded review")
    matches = [r for r in rows if r["sample_id"] == sample_id]
    if len(matches) != 1:
        raise ValueError("Unknown or duplicate sample ID")
    row = matches[0]
    if row.get("review", {}).get("approved") is True:
        raise ValueError("Reopen the approved record explicitly before changing its adjudication")
    _, mask, roi = _arrays(root, row, verify_labels=False)
    if reject_reason is not None:
        if not reject_reason.strip() or roi.any() or np.any(mask != 255):
            raise ValueError("A rejected input requires a reason, empty ROI and all-ignore mask")
    elif not roi.any() or not np.any(mask != 255):
        raise ValueError("Draw an independent ROI and partial human labels before sealing")
    row.update(mask_sha256=sha256_file(_asset(root, row["mask"])),
               roi_sha256=sha256_file(_asset(root, row["roi"])))
    row["review"] = {"approved": True, "reviewed_by": reviewed_by.strip(),
                     "roi_independent": True, "blinded_to_predictions": True,
                     "disposition": "rejected" if reject_reason is not None else "adjudicated",
                     "reason": reject_reason or row.get("review", {}).get("reason")}
    # Human masks alone do not start training or promote a model.
    row["training_approved"] = row.get("role") == "train"
    _write_records(root, rows)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--inventory", required=True)
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--limit", type=int, default=80)
    prepare.add_argument("--seed", type=int, default=17)
    verify = sub.add_parser("verify")
    verify.add_argument("--root", required=True)
    seal = sub.add_parser("seal")
    seal.add_argument("--root", required=True)
    seal.add_argument("--sample-id", required=True)
    seal.add_argument("--reviewed-by", required=True)
    seal.add_argument("--attest-independent-roi", action="store_true")
    seal.add_argument("--attest-blinded", action="store_true")
    seal.add_argument("--reject-reason")
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare_review(args.inventory, args.output, args.limit, args.seed)
    elif args.command == "seal":
        record = seal_review(args.root, args.sample_id, args.reviewed_by,
                             independent_roi=args.attest_independent_roi, blinded=args.attest_blinded,
                             reject_reason=args.reject_reason)
        result = {"sample_id": record["sample_id"], "review": record["review"]}
    else:
        samples = load_local_dataset(args.root)
        result = {"status": "human_adjudication_verified", "records": len(samples),
                  "roles": dict(Counter(r["role"] for r in samples)),
                  "runtime_eligible": False, "local_accuracy_measured": False}
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
