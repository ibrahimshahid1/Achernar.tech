"""Synthetic execution/geometry checks; these establish no target-camera quality."""
from __future__ import annotations

import csv
import hashlib
import json

import numpy as np
from PIL import Image
import pytest

torch = pytest.importorskip("torch")

from ml.coc import CLASS_NAMES, CONTRACT_VERSION
from ml.coc.checkpoint import load_checkpoint
from ml.data_pipeline.public_common import sha256_file
from ml.models.cloud_classifier import CloudSegmenter
from ml.train.adapt_cloud_segmentation import LocalTileDataset, adapt


def _record(width=6, height=4):
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[:, width // 2:] = 1
    roi = np.ones_like(mask, dtype=bool)
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    rgb[:, :width // 2, 0] = 255
    rgb[:, width // 2:, 1] = 255
    return {"sample_id": "synthetic-view", "role": "train", "image": rgb, "mask": mask,
            "roi": roi, "split_group": "synthetic-group", "ancestor_id": "synthetic-source",
            "training_approved": True}


def test_local_training_tiles_preserve_native_aspect_and_categorical_roi():
    record = _record()
    record["roi"][:, :2] = False
    record["mask"][0, 2] = 255
    dataset = LocalTileDataset([record], size=4)
    assert len(dataset) == 2
    assert dataset.plans[0]["geometry"]["views"][0]["crop"] == [0, 0, 4, 4]
    assert dataset.plans[0]["geometry"]["views"][1]["crop"] == [2, 0, 6, 4]
    image, target = dataset[0]
    assert torch.equal(target[:, :2], torch.full((4, 2), 255))
    assert target[0, 2] == 255
    keep = target != 255
    assert torch.equal(image.argmax(0)[keep], target[keep])
    assert dataset.native_counts.tolist() == [3, 12, 0]
    assert dataset.training_counts.tolist() == [6, 16, 0]
    # Counts above include optimization overlap, not independent observations.
    assert len(dataset.plans) == 1


def test_local_adaptation_rejects_nontrain_empty_or_malformed_targets():
    record = _record()
    with pytest.raises(ValueError, match="train-role"):
        LocalTileDataset([{**record, "role": "validation"}], 32)
    with pytest.raises(ValueError, match="No adjudicated"):
        LocalTileDataset([{**record, "roi": np.zeros((4, 6), bool)}], 32)
    with pytest.raises(ValueError, match="native RGB"):
        LocalTileDataset([{**record, "mask": np.full((4, 6), 3, np.uint8)}], 32)


@pytest.fixture
def adaptation_fixture(tmp_path, monkeypatch):
    import ml.coc.local_data as local_data

    base = tmp_path / "base"
    base.mkdir()
    (base / "run.json").write_text('{"fixture": "synthetic model only"}')
    torch.manual_seed(17)
    state = {"contract_version": CONTRACT_VERSION, "class_order": list(CLASS_NAMES), "size": 32,
             "variant": "tiny", "state_dict": CloudSegmenter().state_dict(), "epoch": 1,
             "run_sha256": sha256_file(base / "run.json")}
    checkpoint = base / "best.pt"
    torch.save(state, checkpoint)
    local = tmp_path / "local"
    inventory_rows = []
    for index in range(2):
        image_path = tmp_path / f"input-{index}.png"
        rgb = _record(width=48, height=32)["image"].copy()
        rgb[-1, -1, 2] = index
        Image.fromarray(rgb).save(image_path)
        original_hash = hashlib.sha256(f"source-{index}".encode()).hexdigest()
        inventory_rows.append({"filename": f"source-{index}.CR3", "original_sha256": original_hash,
            "ancestor_id": "sha256:" + original_hash, "preview_path": str(image_path),
            "preview_sha256": sha256_file(image_path),
            "preview_rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
            "preview_width": "48", "preview_height": "32", "camera_model": "Synthetic fixture camera",
            "lens_model": "Synthetic fixture lens", "focal_length_mm": "18",
            "conservative_split_group": f"synthetic-night-{index}", "actual_observing_night": f"night-{index}",
            "prior_annotation_status": "unknown", "render_contract": "synthetic RGB"})
    inventory = tmp_path / "inventory.csv"
    with inventory.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(inventory_rows[0]))
        writer.writeheader()
        writer.writerows(inventory_rows)
    local_data.prepare_review(inventory, local, limit=2)
    rows = [json.loads(line) for line in (local / "records.jsonl").read_text().splitlines()]
    rows[0].update(role="train", role_frozen_before_adaptation=True)
    rows[1].update(role="validation", role_frozen_before_adaptation=True)
    (local / "records.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    Image.fromarray(_record(width=48, height=32)["mask"]).save(local / rows[0]["mask"])
    Image.fromarray(np.full((32, 48), 255, np.uint8)).save(local / rows[0]["roi"])
    local_data.seal_review(local, rows[0]["sample_id"], "Synthetic fixture reviewer",
                           independent_roi=True, blinded=True)
    calls = []
    original_loader = local_data.load_local_dataset

    def approved_train_only(root, roles=None, require_approved=True):
        calls.append((str(root), roles, require_approved))
        assert roles == {"train"} and require_approved is True
        return original_loader(root, roles=roles, require_approved=require_approved)

    monkeypatch.setattr(local_data, "load_local_dataset", approved_train_only)
    config = {"checkpoint": str(checkpoint), "local_root": str(local),
              "output": str(tmp_path / "adapted"), "epochs": 1, "batch_size": 2,
              "learning_rate": 0.0001, "seed": 17, "threads": 1, "device": "cpu"}
    return config, calls, state


def test_fixed_epoch_adaptation_emits_only_bound_unqualified_last_checkpoint(adaptation_fixture):
    config, calls, original = adaptation_fixture
    result = adapt(config)
    from pathlib import Path
    output = Path(config["output"])
    assert (output / "last.pt").is_file() and not (output / "best.pt").exists()
    assert not (output / "model.onnx").exists()
    assert result["status"] == "research_adaptation_unvalidated"
    assert result["runtime_eligible"] is False and result["local_target_domain_qualified"] is False
    assert result["final_test_used"] is False and result["probability_calibrated"] is False
    assert result["source_images"] == result["distinct_split_groups"] == 1
    assert result["training_tiles"] == 2 and len(calls) == 2
    run = json.loads((output / "run.json").read_text())
    _, state = load_checkpoint(output / "last.pt")
    assert state["run_sha256"] == sha256_file(output / "run.json")
    assert state["input_geometry"] == "coc-view-geometry-v1/tiles"
    assert state["training_task"] == "local_adaptation"
    assert run["selection"].startswith("fixed epochs")
    assert run["training_records"][0]["role"] == "train"
    assert any(not torch.equal(original["state_dict"][key], value)
               for key, value in state["state_dict"].items())
    from ml.coc.predict import predict
    with pytest.raises(ValueError, match="explicit geometry"):
        predict("unused.png", output / "legacy-rejected", checkpoint=output / "last.pt")
    from ml.export.export_cloud_segmentation import export
    with pytest.raises(ValueError, match="geometry-aware export"):
        export(output / "last.pt", output / "export-rejected", "unused.png")
    assert not (output / "export-rejected").exists()
    with pytest.raises(ValueError, match="fresh immutable"):
        adapt(config)


@pytest.mark.parametrize("field,value", [
    ("epochs", 0), ("epochs", True), ("batch_size", 0), ("threads", 0),
    ("learning_rate", float("nan")), ("learning_rate", float("inf")),
    ("learning_rate", 0), ("seed", -1),
])
def test_invalid_adaptation_arguments_do_not_emit_output(adaptation_fixture, field, value):
    config, _, _ = adaptation_fixture
    from pathlib import Path
    with pytest.raises(ValueError):
        adapt({**config, field: value})
    assert not Path(config["output"]).exists()


def test_rejected_challenges_are_excluded_without_training_approval(adaptation_fixture, monkeypatch):
    config, _, _ = adaptation_fixture
    import ml.coc.local_data as local_data
    valid = _record(width=48, height=32)
    rejected = {**valid, "sample_id": "rejected-challenge", "training_approved": False,
                "mask": np.full((32, 48), 255, np.uint8), "roi": np.zeros((32, 48), bool),
                "review": {"disposition": "rejected"}}
    monkeypatch.setattr(local_data, "load_local_dataset", lambda *args, **kwargs: [valid, rejected])
    result = adapt(config)
    assert result["source_images"] == 1
    assert result["rejected_input_ids_excluded_from_training"] == ["rejected-challenge"]


def test_dataset_edit_during_training_prevents_checkpoint(adaptation_fixture, monkeypatch):
    config, _, _ = adaptation_fixture
    from pathlib import Path
    original = LocalTileDataset.__getitem__

    def mutate_identity(self, index):
        (Path(config["local_root"]) / "records.jsonl").write_text('{"changed": true}\n')
        return original(self, index)

    monkeypatch.setattr(LocalTileDataset, "__getitem__", mutate_identity)
    with pytest.raises(ValueError, match="dataset identity changed"):
        adapt(config)
    assert not (Path(config["output"]) / "last.pt").exists()


def test_dataset_edit_during_load_prevents_misbinding_loaded_arrays(adaptation_fixture, monkeypatch):
    config, _, _ = adaptation_fixture
    from pathlib import Path
    import ml.coc.local_data as local_data
    original = local_data.load_local_dataset

    def mutate_after_read(*args, **kwargs):
        records = original(*args, **kwargs)
        (Path(config["local_root"]) / "records.jsonl").write_text('{"changed_after_read": true}\n')
        return records

    monkeypatch.setattr(local_data, "load_local_dataset", mutate_after_read)
    with pytest.raises(ValueError, match="dataset identity changed while loading"):
        adapt(config)
    assert not Path(config["output"]).exists()


def test_base_checkpoint_edit_during_load_prevents_output(adaptation_fixture, monkeypatch):
    config, _, _ = adaptation_fixture
    from pathlib import Path
    import ml.train.adapt_cloud_segmentation as adaptation
    original = adaptation.load_checkpoint

    def mutate_after_read(path):
        result = original(path)
        with Path(path).open("ab") as stream:
            stream.write(b"changed after tensor load")
        return result

    monkeypatch.setattr(adaptation, "load_checkpoint", mutate_after_read)
    with pytest.raises(ValueError, match="Base checkpoint identity changed while loading"):
        adapt(config)
    assert not Path(config["output"]).exists()


def test_source_edit_during_training_prevents_checkpoint(adaptation_fixture, monkeypatch):
    config, _, _ = adaptation_fixture
    from pathlib import Path
    import ml.train.adapt_cloud_segmentation as adaptation
    original_get = LocalTileDataset.__getitem__
    original_hash = adaptation.sha256_file
    changed = {"value": False}

    def mark_source_changed(self, index):
        changed["value"] = True
        return original_get(self, index)

    def changed_source_hash(path):
        if changed["value"] and Path(path).resolve() == Path(adaptation.__file__).resolve():
            return "0" * 64
        return original_hash(path)

    monkeypatch.setattr(LocalTileDataset, "__getitem__", mark_source_changed)
    monkeypatch.setattr(adaptation, "sha256_file", changed_source_hash)
    with pytest.raises(ValueError, match="source code changed"):
        adapt(config)
    assert not (Path(config["output"]) / "last.pt").exists()


def test_local_transfer_scores_native_partial_labels_without_opening_holdouts(adaptation_fixture, monkeypatch):
    config, _, _ = adaptation_fixture
    from pathlib import Path
    import ml.coc.local_data as local_data
    import ml.coc.transfer as transfer

    root = Path(config["local_root"])
    # Undo the train-only loader spy, while keeping the real intake validation.
    monkeypatch.undo()
    rows = [json.loads(line) for line in (root / "records.jsonl").read_text().splitlines()]
    rows[0].update(role="development", training_approved=False)
    rows[0]["review"]["approved"] = False
    mask_path = root / rows[0]["mask"]
    with Image.open(mask_path) as image:
        mask = np.asarray(image).copy()
    mask[0, 0] = 255
    Image.fromarray(mask).save(mask_path)
    (root / "records.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    local_data.seal_review(root, rows[0]["sample_id"], "Synthetic fixture reviewer",
                           independent_roi=True, blinded=True)
    # A pending validation mask remains deliberately unavailable/unapproved.
    (root / rows[1]["mask"]).unlink()
    monkeypatch.setattr(transfer, "load_model", lambda *_: (32, lambda x: x * 20,
                                                          {"required_geometry": None}))
    result = transfer.evaluate_local(root, root.parent / "evaluation", checkpoint="fake")
    assert result["evaluated_source_images"] == result["evaluated_groups"] == 1
    assert result["final_test_used"] is False and result["calibration_used"] is False
    assert result["runtime_eligible"] is False and result["local_target_domain_qualified"] is False
    assert len(result["records"]) == 3
    for record in result["records"]:
        assert record["coverage_reference"]["available"] is False
        assert record["cloud_cover_error_percentage_points"] is None
    for mode in ("square", "letterbox", "tiles"):
        overall = result["metrics"][mode]["overall"]
        assert overall["labeled_pixel_count"] == 32 * 48 - 1
        assert overall["pixel_accuracy"] == 1
