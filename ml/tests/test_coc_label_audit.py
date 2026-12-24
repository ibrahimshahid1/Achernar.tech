"""Audit original partial labels without accessing final-test assets."""
from __future__ import annotations

import base64
import hashlib
import io

import numpy as np
from PIL import Image
import pytest

from ml.data_pipeline.import_public_cloud import rasterize_annotation
from ml.data_pipeline.public_common import sha256_file, write_json, write_jsonl
from ml.eval.coc_label_audit import (
    CLASSES,
    CODES,
    NATIVE,
    RESIZED,
    _contamination_geometry,
    _count_pixels,
    _mask_scale,
    _position_prior,
    audit,
)

TRAIN_ID = "2019-12-18-00-00-00"
VALIDATION_ID = "2024-07-14-00-17-51"


def _polygon(label, x1, y1, x2, y2, **metadata):
    return {"label": label, "shape_type": "polygon",
            "points": [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], **metadata}


def test_polygon_layers_account_for_multiclass_overlap_exclusively():
    annotation = {
        "imageWidth": NATIVE, "imageHeight": NATIVE,
        "shapes": [_polygon("sky", 0, 0, 9, 9), _polygon("contination", 5, 0, 14, 9),
                   _polygon("cloud", 7, 0, 9, 9),
                   {"label": "contamination", "shape_type": "linestrip", "points": [[20, 20], [22, 22]]}],
    }
    mask, _, _ = rasterize_annotation(annotation)
    geometry = _contamination_geometry(annotation, mask)
    assert geometry["conflict_pixels"] == 50
    assert geometry["polygon_combinations"] == {
        "unannotated": NATIVE**2 - 150, "sky": 50, "cloud": 0, "sky+cloud": 0,
        "contamination": 50, "sky+contamination": 20, "cloud+contamination": 0,
        "sky+cloud+contamination": 30,
    }
    assert [event["action"] for event in geometry["events"]] == ["explicit_spelling_alias", "open_shape_ignored"]
    assert mask[0, 7] == mask[20, 20] == 255
    mask[0, 7] = 2
    with pytest.raises(ValueError, match="do not reproduce"):
        _contamination_geometry(annotation, mask)


def test_nearest_neighbor_audit_detects_subcell_label_loss_without_filling_ignore():
    mask = np.full((NATIVE, NATIVE), 255, dtype=np.uint8)
    mask[0, 0] = 2
    mask[4:8, 4:8] = 1
    scaled, counts = _mask_scale(mask)
    assert scaled.shape == (RESIZED, RESIZED)
    assert scaled[0, 0] == 255 and scaled[1, 1] == 1
    assert counts["native"].tolist() == [0, 16, 1, NATIVE**2 - 17]
    assert counts["resized"].tolist() == [0, 1, 0, RESIZED**2 - 1]
    assert counts["expanded_matching_native"].tolist() == [0, 16, 0, NATIVE**2 - 17]
    for coordinates in _count_pixels(mask).values():
        assert coordinates.reshape(-1, len(CLASSES)).sum(axis=0).tolist() == counts["native"].tolist()


def test_position_prior_accounts_for_score_ties_and_unsupported_validation_bins():
    training = np.array([[4, 0, 2, 20], [0, 2, 1, 15], [0, 0, 0, 18]])
    validation = np.array([[1, 0, 0, 20], [1, 2, 1, 15], [1, 0, 4, 13]])
    summary = _position_prior(training, validation)
    assert summary["validation_pixels_at_unsupported_training_positions"] == 5
    assert summary["contamination_average_precision"] == 0.5
    assert summary["metrics"]["confusion_matrix"] == [[2, 1, 0], [0, 2, 0], [4, 1, 0]]
    validation[:, 2] = 0
    assert _position_prior(training, validation)["contamination_average_precision"] is None


def _make_development_frame(root, sample, split, rgb_value):
    fields = {"image": f"images/{sample}.png", "mask": f"masks/{sample}.png",
              "annotation": f"annotations/{sample}.json"}
    rgb = Image.new("RGB", (NATIVE, NATIVE), (rgb_value, 20, 30))
    encoded = io.BytesIO()
    rgb.save(encoded, "PNG")
    data = encoded.getvalue()
    annotation = {
        "imageWidth": NATIVE, "imageHeight": NATIVE, "imageData": base64.b64encode(data).decode(),
        "shapes": [_polygon("sky", 64, 64, 127, 127), _polygon("cloud", 144, 144, 159, 159),
                   _polygon("contamination", 256, 256, 319, 319)],
    }
    mask, ledger, conflicts = rasterize_annotation(annotation)
    (root / fields["image"]).write_bytes(data)
    Image.fromarray(mask).save(root / fields["mask"])
    write_json(root / fields["annotation"], annotation)
    return fields | {
        "sample_id": sample, "split": split, "image_sha256": sha256_file(root / fields["image"]),
        "mask_sha256": sha256_file(root / fields["mask"]),
        "source_annotation_sha256": sha256_file(root / fields["annotation"]),
        "source_embedded_image_sha256": hashlib.sha256(data).hexdigest(),
        "rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(), "ancestor": "segmentation.zip:" + sample,
        "source_timestamp": sample[:10] + "T" + sample[11:].replace("-", ":"),
        "split_group": "lenghu-episode:" + sample[:10],
        "source_id": "LenghuSky-8/human", "label_type": "human_partial_regions",
        "camera_era": "before_geometry_change" if split == "train" else "after_geometry_change",
        "transparency_label": None, "five_class_label": None, "training_eligible": True,
        "pixel_counts": {str(code): int((mask == code).sum()) for code in CODES},
        "annotation_events": ledger, "conflict_pixels_ignored": conflicts,
    }


@pytest.fixture
def mirror(tmp_path):
    for folder in ("images", "masks", "annotations"):
        (tmp_path / folder).mkdir()
    records = [_make_development_frame(tmp_path, TRAIN_ID, "train", 10),
               _make_development_frame(tmp_path, VALIDATION_ID, "validation", 20),
               {"split": "test", "sample_id": "HOLDOUT_SENTINEL"}]
    write_jsonl(tmp_path / "records.jsonl", records)
    write_json(tmp_path / "manifest.json", {
        "dataset_id": "lenghu_sky8_human", "task": "cloud_segmentation", "records": "records.jsonl",
        "contract": {"classes": dict(zip(map(str, CODES), CLASSES, strict=True))},
        "split_counts": {"train": 1, "validation": 1, "test": 1},
    })
    return tmp_path, records


def test_audit_reads_only_dev_assets_and_matches_reference_support(mirror):
    root, _ = mirror
    stratum = {"image_count": 1, "ignored_pixel_count": RESIZED**2 - 528,
               "per_class": {"sky": {"support": 256}, "cloud": {"support": 16},
                             "contamination": {"support": 256}}}
    reference = {
        "config": {"size": RESIZED}, "final_test_used": False,
        "training_images": 1, "validation_images": 1, "training_pixel_counts": [256, 16, 256],
        "dataset": {f"{filename.split('.')[0]}_sha256": sha256_file(root / filename)
                    for filename in ("manifest.json", "records.jsonl")},
        "baseline": {"metrics": {"overall": stratum,
                                 "by_episode": {"lenghu-episode:2024-07-14": stratum},
                                 "by_camera_era": {"after_geometry_change": stratum}}},
    }
    write_json(root / "reference.json", reference)
    report = audit(root, root / "reference.json")
    assert report["final_test_used"] is False
    assert report["audited_records"] == {"train": 1, "validation": 1}
    assert report["source"]["reference_run_sha256"] == sha256_file(root / "reference.json")
    assert {row["id"] for row in report["image_receipts"]} == {TRAIN_ID, VALIDATION_ID}
    assert report["flagged_validation_episodes"]["lenghu-episode:2024-07-14"] == "present"
    reference["training_pixel_counts"][2] += 1
    write_json(root / "reference.json", reference)
    with pytest.raises(ValueError, match="population differs"):
        audit(root, root / "reference.json")


def test_audit_rejects_changed_annotation_bytes_or_cross_split_duplicate(mirror):
    root, records = mirror
    path = root / records[1]["annotation"]
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="annotation digest mismatch"):
        audit(root)
    records[1]["rgb_sha256"] = records[0]["rgb_sha256"]
    write_jsonl(root / "records.jsonl", records)
    with pytest.raises(ValueError, match="rgb_sha256 crosses train and validation"):
        audit(root)
