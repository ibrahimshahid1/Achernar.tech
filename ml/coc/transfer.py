"""Compare explicit view geometries on adjudicated local development images.

python -m ml.coc.transfer --bundle ... --dataset ... --output ...
No model is selected or deployed, and no public final-test asset is opened.
"""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ml.coc.geometry import MODES, infer_views, read_rgb
from ml.coc.inference import summarize_logits
from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval.cloud_segmentation_metrics import CloudSegmentationMetrics


def load_model(checkpoint=None, bundle=None, threads=2):
    if bool(checkpoint) == bool(bundle):
        raise ValueError("Choose exactly one checkpoint or bundle")
    if type(threads) is not int or threads < 1:
        raise ValueError("Threads must be positive")
    if checkpoint:
        import torch
        from ml.coc.checkpoint import load_checkpoint
        digest = sha256_file(checkpoint)
        model, state = load_checkpoint(checkpoint)
        if sha256_file(checkpoint) != digest:
            raise ValueError("Checkpoint changed while loading")
        torch.set_num_threads(threads)
        def forward(x):
            with torch.inference_mode():
                return model(torch.from_numpy(x)).numpy()
        return state["size"], forward, {"checkpoint_sha256": digest,
            "backend": "pytorch_cpu", "required_geometry": state.get("input_geometry")}
    import onnxruntime as ort
    from ml.coc.predict import verify_bundle
    manifest_digest = sha256_file(Path(bundle) / "manifest.json")
    manifest = verify_bundle(bundle)
    digest = sha256_file(Path(bundle) / "model.onnx")
    if digest != manifest["files_sha256"]["model.onnx"]:
        raise ValueError("ONNX graph changed after bundle verification")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    session = ort.InferenceSession(str(Path(bundle) / "model.onnx"), opts, providers=["CPUExecutionProvider"])
    size = manifest["image_size"]
    if (len(session.get_inputs()) != 1 or session.get_inputs()[0].name != "image"
            or session.get_inputs()[0].type != "tensor(float)"
            or session.get_inputs()[0].shape != ["batch", 3, size, size]
            or len(session.get_outputs()) != 1 or session.get_outputs()[0].name != "logits"
            or session.get_outputs()[0].type != "tensor(float)"
            or session.get_outputs()[0].shape != ["batch", 3, size, size]):
        raise ValueError("ONNX graph differs from declared input/output")
    if sha256_file(Path(bundle) / "model.onnx") != digest or sha256_file(Path(bundle) / "manifest.json") != manifest_digest:
        raise ValueError("Bundle changed while loading")
    return size, lambda x: session.run(["logits"], {"image": x})[0], {
        "onnx_sha256": digest, "manifest_sha256": manifest_digest, "backend": "onnxruntime_cpu",
        "required_geometry": None,
        "bundle_geometry": json.loads((Path(bundle) / "preprocess.json").read_text())}


def view_summary(logits, rgb, roi, domain="unknown"):
    summary, classes, _ = summarize_logits(logits, roi)
    reason = None
    if domain not in {"wide_field", "all_sky"}:
        reason = "telescope_view_unsupported" if domain == "telescope" else "input_domain_required"
    elif roi is not None and roi.any() and np.all(np.ptp(rgb[roi].astype(np.float32), axis=0) <= 0):
        reason = "uninformative_rgb_input"
    if reason:
        summary.update(status="abstained", reason=reason, cloud_fraction_of_classified_sky=None,
                       mean_soft_cloud_share_of_sky=None)
    summary.update(view_domain=domain, local_target_domain_qualified=False)
    return summary, classes


def coverage_reference(mask, roi):
    """Partial polygons cannot establish a precise whole-ROI cloud fraction."""
    if roi is None or not roi.any() or (mask[roi] == 255).any():
        return {"available": False, "reason": "complete_adjudicated_roi_required"}
    sky, cloud, contamination = [int(((mask == k) & roi).sum()) for k in range(3)]
    return {"available": True, "roi_pixels": int(roi.sum()),
            "cloud_area_fraction_of_roi": cloud / int(roi.sum()),
            "contamination_area_fraction_of_roi": contamination / int(roi.sum()),
            "cloud_fraction_of_classified_sky": cloud / (sky + cloud) if sky + cloud else None}


def _fresh_output(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Use a fresh immutable transfer output directory")
    return output


def _capture_sources(output):
    root = Path(__file__).resolve().parents[2]
    names = ["ml/coc/transfer.py", "ml/coc/geometry.py", "ml/coc/local_data.py", "ml/coc/inference.py",
             "ml/coc/predict.py", "ml/coc/checkpoint.py", "ml/eval/cloud_segmentation_metrics.py"]
    fingerprints = {}
    for name in names:
        data = (root / name).read_bytes()
        target = output / "source_snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        fingerprints[name] = hashlib.sha256(data).hexdigest()
    return {"sources_sha256": fingerprints,
            "versions": {name: version(name) for name in ("numpy", "pillow", "torch", "onnxruntime")}}


def _unchanged_sources(provenance):
    root = Path(__file__).resolve().parents[2]
    if any(sha256_file(root / name) != digest for name, digest in provenance["sources_sha256"].items()):
        raise ValueError("Transfer sources changed during inference; use a fresh run")


def _check_modes(modes, artifact):
    if not modes or len(set(modes)) != len(modes) or any(m not in MODES for m in modes):
        raise ValueError("Choose unique supported geometry modes")
    required = artifact.get("required_geometry")
    if required and any(required != f"coc-view-geometry-v1/{mode}" for mode in modes):
        raise ValueError("Adapted checkpoint requires its recorded training geometry")


def _write_maps(output, stem, mode, classes, rgb):
    destination = output / mode
    destination.mkdir(exist_ok=True)
    path = destination / f"{stem}-classes.png"
    Image.fromarray(classes).save(path)
    colors = np.array([[50, 120, 220], [240, 240, 240], [230, 110, 40]], np.uint8)
    Image.fromarray((.55 * rgb + .45 * colors[classes]).astype(np.uint8)).save(destination / f"{stem}-overlay.png")
    return {"path": str(path.relative_to(output)), "sha256": sha256_file(path)}


def predict_view(image, output, checkpoint=None, bundle=None, roi=None, domain="unknown", modes=MODES):
    size, forward, artifact = load_model(checkpoint, bundle)
    _check_modes(modes, artifact)
    input_hash, roi_hash = sha256_file(image), sha256_file(roi) if roi else None
    rgb = read_rgb(image)
    region = None
    if roi:
        with Image.open(roi) as source:
            region = np.asarray(source.convert("L"))
        if region.shape != rgb.shape[:2] or not np.isin(region, [0, 1, 255]).all():
            raise ValueError("ROI must be binary and match native image geometry")
        region = region > 0
    output = _fresh_output(output)
    provenance = _capture_sources(output)
    records = []
    for mode in modes:
        logits, plan, views = infer_views(rgb, size, forward, mode)
        summary, classes = view_summary(logits, rgb, region, domain)
        records.append({"mode": mode, "geometry": plan, "summary": summary,
                        "model_views_fp32_sha256": [hashlib.sha256(x.tobytes()).hexdigest() for x in views],
                        "class_map": _write_maps(output, "input", mode, classes, rgb)})
    if sha256_file(image) != input_hash or (roi and sha256_file(roi) != roi_hash):
        raise ValueError("Rendered image or independent ROI changed during inference")
    _unchanged_sources(provenance)
    report = {**provenance, "artifact": artifact, "image_sha256": input_hash,
              "roi_sha256": roi_hash, "records": records,
              "accuracy_measured": False, "local_target_domain_qualified": False, "runtime_eligible": False,
              "limitation": "Geometry experiment on source-trained weights, not a corrected or qualified local model."}
    write_json(output / "transfer.json", report)
    return report


def evaluate_local(dataset, output, checkpoint=None, bundle=None, roles=("development",), modes=MODES):
    from ml.coc.local_data import load_local_dataset
    # This is a development tool. Final test and calibration are kept out of tuning.
    if not roles or not set(roles).issubset({"development", "validation"}):
        raise ValueError("Transfer comparison accepts development/validation roles only")
    root = Path(dataset)
    dataset_hashes = {name: sha256_file(root / name) for name in ("dataset.json", "records.jsonl")}
    samples = load_local_dataset(dataset, roles=roles, require_approved=True)
    if any(sha256_file(root / name) != digest for name, digest in dataset_hashes.items()):
        raise ValueError("Local dataset changed while loading")
    if not samples:
        raise ValueError("No adjudicated local samples for the requested roles")
    size, forward, artifact = load_model(checkpoint, bundle)
    _check_modes(modes, artifact)
    output = _fresh_output(output)
    provenance = _capture_sources(output)
    metrics = {mode: CloudSegmentationMetrics() for mode in modes}
    records = []
    for index, sample in enumerate(samples):
        rgb, mask, region = sample["image"], sample["mask"], sample["roi"]
        domain = sample.get("view_domain") or {"lens": "wide_field", "fisheye": "all_sky"}.get(
            sample.get("optics", {}).get("kind"), "unknown")
        if domain not in {"wide_field", "all_sky"}:
            raise ValueError("Local segmentation requires an explicit lens-sky view")
        target = np.where(region, mask, 255).astype(np.uint8)
        truth = coverage_reference(mask, region)
        for mode in modes:
            logits, plan, views = infer_views(rgb, size, forward, mode)
            summary, classes = view_summary(logits, rgb, region, domain)
            metrics[mode].update(classes, target, split_groups=sample["split_group"],
                                 camera_eras=sample.get("camera_body") or "unknown")
            pred, actual = summary["cloud_fraction_of_classified_sky"], truth.get("cloud_fraction_of_classified_sky")
            records.append({"sample_id": sample["sample_id"], "role": sample["role"],
                "split_group": sample["split_group"], "camera_body": sample.get("camera_body"),
                "optics": sample["optics"], "mode": mode, "geometry": plan, "summary": summary,
                "model_views_fp32_sha256": [hashlib.sha256(x.tobytes()).hexdigest() for x in views],
                "coverage_reference": truth,
                "cloud_cover_error_percentage_points": 100 * (pred - actual) if pred is not None and actual is not None else None,
                "class_map": _write_maps(output, f"sample-{index:04d}", mode, classes, rgb)})
    if any(sha256_file(root / name) != digest for name, digest in dataset_hashes.items()):
        raise ValueError("Local dataset changed during evaluation")
    # Revalidate the selected masks/images/ROIs, without opening other roles.
    load_local_dataset(dataset, roles=roles, require_approved=True)
    _unchanged_sources(provenance)
    report = {**provenance, "artifact": artifact, "dataset_sha256": dataset_hashes,
        "evaluated_source_images": len(samples), "evaluated_groups": len({s["split_group"] for s in samples}),
        "evaluated_assets": [{key: sample["record"][key] for key in
            ("sample_id", "original_sha256", "image_sha256", "mask_sha256", "roi_sha256")} for sample in samples],
        "roles": list(roles), "metrics": {mode: value.compute() for mode, value in metrics.items()},
        "records": records, "local_target_domain_qualified": False, "runtime_eligible": False,
        "final_test_used": False, "calibration_used": False,
        "limitations": ["Partial native masks measure annotated pixels only; complete ROI required for coverage error.",
            "Native-grid logit interpolation adds no spatial model detail.",
            "No automatic geometry selection, calibration, deployment or independent-night claim.",
            "Existing R50 collection remains development material even after human annotation."]}
    write_json(output / "transfer.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--checkpoint")
    model.add_argument("--bundle")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset")
    source.add_argument("--image")
    parser.add_argument("--roi")
    parser.add_argument("--view-domain", choices=["unknown", "wide_field", "all_sky", "telescope"], default="unknown")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--roles", nargs="+", choices=["development", "validation"], default=["development"])
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.dataset:
        if args.roi or args.view_domain != "unknown":
            parser.error("Dataset geometry/domain/ROI comes from its adjudicated records")
        report = evaluate_local(args.dataset, args.output, args.checkpoint, args.bundle, args.roles, args.modes)
    else:
        report = predict_view(args.image, args.output, args.checkpoint, args.bundle, args.roi, args.view_domain, args.modes)
    print(json.dumps({"output": args.output, "runtime_eligible": report["runtime_eligible"]}))


if __name__ == "__main__":
    main()
