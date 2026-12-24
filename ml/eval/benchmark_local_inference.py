"""Verify local research bundles and time CPU ONNX inference on fixed fixtures.

Run from the repo root in an environment with the ML dependencies installed:
    python -m ml.eval.benchmark_local_inference --output /tmp/local-inference.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import onnxruntime as ort
import torch
import torchvision

from ml.coc.predict import verify_bundle
from ml.data_pipeline.public_common import sha256_file
from ml.models.focus_quality_cnn import FocusQualityEstimator
from ml.preprocess.normalize import robust_normalize


REPO_ROOT = Path(__file__).resolve().parents[2]
COC_ROOT = REPO_ROOT / "ml/artifacts/coc"
FQE_HOME = REPO_ROOT / "models/focus_quality/1.1.0"
ATOL = 1e-4
WARMUP = 5
COC_CASES = ("real_image", "black", "white", "random_batch2")


def cpu_session(path, input_shape, output_shapes):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    inputs = {item.name: item.shape for item in session.get_inputs() if item.type == "tensor(float)"}
    outputs = {item.name: item.shape for item in session.get_outputs() if item.type == "tensor(float)"}
    if (len(session.get_inputs()) != 1 or inputs != {"image": input_shape}
            or len(session.get_outputs()) != len(output_shapes) or outputs != output_shapes):
        raise ValueError(f"ONNX tensor contract mismatch in {path}")
    return session


def parity(reference, actual, shape, label, rtol=0.0):
    for values in (reference, actual):
        if values.shape != shape or values.dtype != np.float32 or not np.isfinite(values).all():
            raise ValueError(f"{label} requires finite FP32 output of shape {shape}")
    error = float(np.abs(reference - actual).max())
    if not np.allclose(actual, reference, atol=ATOL, rtol=rtol):
        raise ValueError(f"{label} exceeds parity tolerance: max absolute error {error:.6g}")
    return error


def benchmark(session, image, iterations):
    inputs = {"image": image}
    for _ in range(WARMUP):
        session.run(None, inputs)
    elapsed_ms = []
    for _ in range(iterations):
        started = perf_counter_ns()
        session.run(None, inputs)
        elapsed_ms.append((perf_counter_ns() - started) / 1e6)
    p50, p95 = np.percentile(elapsed_ms, [50, 95])
    return {"shape": list(image.shape), "p50_ms": float(p50), "p95_ms": float(p95)}


def check_coc(bundle, iterations):
    manifest = verify_bundle(bundle)
    if not {"golden.npz", "parity.json"} <= manifest["files_sha256"].keys():
        raise ValueError(f"Golden fixtures and their provenance are not hash-bound in {bundle}")
    provenance = json.loads((bundle / "parity.json").read_text())
    if provenance.get("final_test_used") is not False:
        raise ValueError(f"Golden fixture provenance does not attest to a sealed final test in {bundle}")
    size = manifest["image_size"]
    session = cpu_session(bundle / "model.onnx", ["batch", 3, size, size],
                          {"logits": ["batch", 3, size, size]})
    cases = {}
    with np.load(bundle / "golden.npz", allow_pickle=False) as golden:
        for case in COC_CASES:
            image = golden[f"{case}_image"]
            shape = (2 if case == "random_batch2" else 1, 3, size, size)
            if image.shape != shape or image.dtype != np.float32 or not np.isfinite(image).all():
                raise ValueError(f"Invalid COC fixture {case} in {bundle}")
            reference = golden[f"{case}_logits"]
            [logits] = session.run(["logits"], {"image": image})
            error = parity(reference, logits, shape, f"{bundle.name}/{case}", rtol=ATOL)
            cases[case] = {
                "max_abs_logit_error": error,
                "argmax_differences": int(np.count_nonzero(logits.argmax(1) != reference.argmax(1))),
            }
        latency = benchmark(session, golden["real_image_image"], iterations)
    return {
        "bundle_manifest_sha256": sha256_file(bundle / "manifest.json"),
        "files_sha256": manifest["files_sha256"],
        "golden_image_source_sha256": provenance["real_image_sha256"],
        "parity_tolerance": {"absolute": ATOL, "relative": ATOL},
        "parity": cases,
        "timing": {"fixture": "bundle golden real_image tensor", **latency},
    }


def fqe_fixture():
    # Fixed, astronomically motivated widths on varying linear backgrounds.
    y, x = np.indices((64, 64), dtype=np.float32)
    crops = []
    for index in range(16):
        width = 1.0 + index / 4
        radius_sq = (x - (30.25 + index % 3)) ** 2 + (y - 31.5) ** 2
        raw = (900 + x - 0.25 * y) + (500 + 10 * index) / (1 + radius_sq / width**2) ** 2.5
        normalized, _ = robust_normalize(raw)
        crops.append(normalized)
    return np.ascontiguousarray(np.stack(crops)[:, None])


def check_fqe(bundle, iterations):
    files = {
        name: sha256_file(bundle / name)
        for name in ("metadata.json", "model.onnx", "focus_quality_fqe.pt", "calibration.json", "norm_params.json")
    }
    metadata = json.loads((bundle / "metadata.json").read_text())
    info = metadata["training_info"]
    candidate = info["candidate"]
    calibration = json.loads((bundle / "calibration.json").read_text())
    if (metadata["sha256"] != files["model.onnx"] or calibration["model_sha256"] != files["model.onnx"]
            or calibration["model_filename"] != "model.onnx"
            or candidate["model_sha256"] != files["focus_quality_fqe.pt"]):
        raise ValueError(f"FQE model SHA-256 binding failed in {bundle}")
    norm = json.loads((bundle / "norm_params.json").read_text())
    if (norm["scheme"], norm["p_lo"], norm["p_hi"], norm["scale_to"]) != ("per_crop_percentile", 1, 99, [0, 1]):
        raise ValueError(f"Unsupported FQE normalization in {bundle}")
    image_shape = ["batch", 1, 64, 64]
    output_shapes = {"mu_log_hfr": ["batch"], "log_var": ["batch"]}
    if (metadata["framework"] != "onnx" or metadata["input_format"] != {"image": image_shape}
            or metadata["output_format"] != output_shapes):
        raise ValueError(f"FQE metadata tensor contract mismatch in {bundle}")
    session = cpu_session(bundle / "model.onnx", image_shape, output_shapes)
    model = FocusQualityEstimator(pretrained=False).eval()
    weights = torch.load(bundle / "focus_quality_fqe.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    image = fqe_fixture()
    with torch.inference_mode():
        reference = model(torch.from_numpy(image))
    actual = session.run(list(output_shapes), {"image": image})
    errors = {
        name: parity(expected.numpy(), predicted, (len(image),), name)
        for name, expected, predicted in zip(output_shapes, reference, actual, strict=True)
    }
    return {
        "files_sha256": files,
        "metadata_seed": info["seed"],
        "candidate_seed": candidate["seed"],
        "seed_consistent": info["seed"] == candidate["seed"],
        "fixture_tensor_sha256": hashlib.sha256(image.astype("<f4", copy=False).tobytes()).hexdigest(),
        "parity_tolerance": {"absolute": ATOL, "relative": 0.0},
        "parity_max_abs_error": errors,
        "timing": {"fixture": "16 synthetic Moffat star crops", **benchmark(session, image, iterations)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coc-human", type=Path, default=COC_ROOT / "human-tiny-v1")
    parser.add_argument("--coc-teacher", type=Path, default=COC_ROOT / "human-teacher-tiny-v1")
    parser.add_argument("--fqe", type=Path, default=FQE_HOME)
    parser.add_argument("--output", type=Path, required=True, help="new JSON receipt path")
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be positive")
    if args.output.exists():
        parser.error("--output must be a new path")
    torch.set_num_threads(1)
    receipt = {
        "schema": "achernar-local-inference-v1",
        "environment": {
            "platform": platform.platform(), "python": platform.python_version(),
            "numpy": np.__version__, "onnxruntime": ort.__version__,
            "torch": torch.__version__, "torchvision": torchvision.__version__,
        },
        "timing": {
            "provider": "CPUExecutionProvider", "intra_op_threads": 1, "inter_op_threads": 1,
            "warmup_iterations": WARMUP, "timed_iterations": args.iterations,
            "scope": "ONNX session.run only (no session creation or preprocessing)",
        },
        "public_final_test_opened": False,
        "coc_human": check_coc(args.coc_human, args.iterations),
        "coc_teacher": check_coc(args.coc_teacher, args.iterations),
        "fqe": check_fqe(args.fqe, args.iterations),
    }
    with args.output.open("x") as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
