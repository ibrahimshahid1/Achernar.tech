"""Synthetic fixtures verify label intake, never astronomical model quality."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from ml.coc.local_data import (EXISTING_GROUP, inventory_optics, load_local_dataset,
                               prepare_review, seal_review, select_review_rows)
from ml.data_pipeline.public_common import sha256_file


def write_rows(root, rows):
    (root / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def read_rows(root):
    return [json.loads(line) for line in (root / "records.jsonl").read_text().splitlines()]


@pytest.fixture
def packet(tmp_path):
    rows = []
    for i in range(4):
        path = tmp_path / f"input-{i}.png"
        rgb = np.zeros((4, 6, 3), np.uint8)
        rgb[:, :, 0] = np.arange(6)[None] + i * 30
        Image.fromarray(rgb).save(path)
        original_hash = hashlib.sha256(f"original-{i}".encode()).hexdigest()
        rows.append({"filename": f"original-{i}.CR3", "original_sha256": original_hash,
            "ancestor_id": "sha256:" + original_hash, "preview_path": str(path),
            "preview_sha256": sha256_file(path), "preview_rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
            "preview_width": "6", "preview_height": "4", "camera_model": "Fixture camera",
            "lens_model": "Fixture lens", "focal_length_mm": "18" if i < 2 else "45",
            "conservative_split_group": f"independent-night-{i}", "actual_observing_night": f"night-{i}",
            "prior_annotation_status": "invalid_input" if i == 3 else "unknown",
            "capture_family_proxy": f"run-{i}", "iso": "800", "exposure_seconds": "4",
            "render_contract": "native RGB fixture"})
    inventory = tmp_path / "inventory.csv"
    with inventory.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    root = tmp_path / "packet"
    prepare_review(inventory, root, limit=4)
    return root


def adjudicate(root, row):
    mask = np.full((4, 6), 255, np.uint8)
    mask[1, 1:4] = [0, 1, 2]
    roi = np.zeros_like(mask)
    roi[1:3, 1:5] = 255
    Image.fromarray(mask).save(root / row["mask"])
    Image.fromarray(roi).save(root / row["roi"])
    return seal_review(root, row["sample_id"], "Human fixture reviewer", independent_roi=True, blinded=True)


def test_preparation_is_input_only_native_and_never_approves(packet):
    rows = read_rows(packet)
    assert len(rows) == 4
    for row in rows:
        assert row["review"]["approved"] is False
        assert row["training_approved"] is False and row["runtime_eligible"] is False
        assert row["mask_sha256"] is None and row["roi_sha256"] is None
        assert np.all(np.asarray(Image.open(packet / row["mask"])) == 255)
        assert not np.asarray(Image.open(packet / row["roi"])).any()
        assert row["optics"]["kind"] == "lens"
        assert "prior_cloud_class_code" not in row
    assert "No model maps" in (packet / "index.html").read_text()
    assert len(load_local_dataset(packet, require_approved=False)) == 4
    with pytest.raises(ValueError, match="Human approval"):
        load_local_dataset(packet)
    with pytest.raises(ValueError, match="fresh"):
        prepare_review(packet / "inventory.csv", packet)


def test_selection_deterministic_includes_invalid_and_primary_focal_length():
    rows = [{"filename": str(i), "original_sha256": str(i), "focal_length_mm": "18" if i < 20 else "45",
             "prior_annotation_status": "invalid" if i >= 38 else "unknown", "capture_family_proxy": str(i % 3),
             "iso": "800", "exposure_seconds": "4"} for i in range(40)]
    selected = select_review_rows(rows, limit=12, seed=4)
    assert selected == select_review_rows(rows[::-1], limit=12, seed=4)
    assert {"38", "39"} <= {r["filename"] for r in selected}
    assert sum(r["focal_length_mm"] == "18" for r in selected) >= 5
    with pytest.raises(ValueError, match="all invalid"):
        select_review_rows(rows, limit=1)


def test_explicit_seal_hashes_real_native_partial_masks_and_roi(packet):
    row = read_rows(packet)[0]
    with pytest.raises(ValueError, match="explicitly attest"):
        seal_review(packet, row["sample_id"], "Human", independent_roi=False, blinded=True)
    with pytest.raises(ValueError, match="Draw an independent"):
        seal_review(packet, row["sample_id"], "Human", independent_roi=True, blinded=True)
    adjudicate(packet, row)
    # Select one role without reading unrelated pending rows.
    rows = read_rows(packet)
    rows[0].update(role="validation", role_frozen_before_adaptation=True)
    write_rows(packet, rows)
    loaded = load_local_dataset(packet, roles={"validation"})
    assert len(loaded) == 1 and loaded[0]["image"].shape == (4, 6, 3)
    assert loaded[0]["roi"].dtype == bool and set(np.unique(loaded[0]["mask"])) == {0, 1, 2, 255}
    assert loaded[0]["record"]["image"] == row["image"]
    assert Path(loaded[0]["image_path"]).is_absolute()
    assert loaded[0]["mask"][0, 0] == 255
    Image.new("L", (6, 4)).save(packet / row["mask"])
    with pytest.raises(ValueError, match="hash"):
        load_local_dataset(packet, roles={"validation"})


@pytest.mark.parametrize("field,array", [
    ("mask", np.full((4, 6), 3, np.uint8)),
    ("roi", np.full((4, 6), 128, np.uint8)),
    ("mask", np.full((2, 3), 255, np.uint8)),
])
def test_bad_mask_ontology_or_geometry_rejected_before_seal(packet, field, array):
    row = read_rows(packet)[0]
    Image.fromarray(array).save(packet / row[field])
    with pytest.raises(ValueError, match="native geometry"):
        seal_review(packet, row["sample_id"], "Human", independent_roi=True, blinded=True)


def test_labels_outside_independent_roi_are_rejected(packet):
    row = read_rows(packet)[0]
    mask = np.full((4, 6), 255, np.uint8)
    mask[0, 0] = 0
    Image.fromarray(mask).save(packet / row["mask"])
    with pytest.raises(ValueError, match="inside the independent"):
        seal_review(packet, row["sample_id"], "Human", independent_roi=True, blinded=True)


def test_invalid_challenge_can_only_be_explicitly_rejected_with_empty_masks(packet):
    rows = read_rows(packet)
    row = rows[0]
    seal_review(packet, row["sample_id"], "Human", independent_roi=True, blinded=True,
                reject_reason="No usable sky signal")
    rows = read_rows(packet)
    rows[0].update(role="validation", role_frozen_before_adaptation=True)
    write_rows(packet, rows)
    sample = load_local_dataset(packet, roles={"validation"})[0]
    assert not sample["roi"].any() and (sample["mask"] == 255).all()
    assert sample["review"]["disposition"] == "rejected"


def test_train_filter_checks_leakage_metadata_without_opening_holdout_assets(packet):
    rows = read_rows(packet)
    adjudicate(packet, rows[0])
    rows = read_rows(packet)
    rows[0].update(role="train", role_frozen_before_adaptation=True)
    rows[1].update(role="test", role_frozen_before_adaptation=True)
    write_rows(packet, rows)
    (packet / rows[1]["image"]).unlink()
    assert len(load_local_dataset(packet, roles={"train"})) == 1
    rows[1]["independent_night_id"] = rows[0]["independent_night_id"]
    write_rows(packet, rows)
    with pytest.raises(ValueError, match="night crosses"):
        load_local_dataset(packet, roles={"train"})


def test_frozen_inventory_prevents_reclassifying_existing_source_identity(packet):
    rows = read_rows(packet)
    rows[0]["split_group"] = "manufactured-new-independent-night"
    write_rows(packet, rows)
    with pytest.raises(ValueError, match="frozen inventory"):
        load_local_dataset(packet, require_approved=False)


def test_existing_r50_never_becomes_holdout_but_allows_explicit_training(packet):
    rows = read_rows(packet)
    adjudicate(packet, rows[0])
    rows = read_rows(packet)
    rows[0].update(existing_reviewed_collection=True, role="test", role_frozen_before_adaptation=True)
    write_rows(packet, rows)
    with pytest.raises(ValueError, match="development/training only"):
        load_local_dataset(packet, roles={"test"})
    rows[0]["role"] = "train"
    write_rows(packet, rows)
    assert len(load_local_dataset(packet, roles={"train"})) == 1
    rows[0]["role_frozen_before_adaptation"] = False
    write_rows(packet, rows)
    with pytest.raises(ValueError, match="freeze local roles"):
        load_local_dataset(packet, roles={"train"})


@pytest.mark.parametrize("patch", [{"optics_kind": "telescope"}, {"telescope": "Z114"},
                                  {"barlow": "2"}, {"focal_length_mm": "nan"}])
def test_telescope_or_invalid_optics_never_enter_local_segmenter(patch):
    with pytest.raises(ValueError, match="optics|focal length"):
        inventory_optics({"lens_model": "Lens", "focal_length_mm": "18", **patch})

