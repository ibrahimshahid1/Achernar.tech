"""Replay Lenghu-fitted cloud confidence maps on frozen KHOnet inputs."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import numpy as np
from scipy.special import expit
import torch

from ml.data_pipeline.public_common import sha256_file, write_json, write_jsonl
from ml.eval import coc_external, coc_kho, coc_kho_inputs, coc_kho_intervention
from ml.eval import coc_calibrated_kho_summary as summary
from ml.eval import coc_transfer_correction as prior
from ml.train import coc_transfer_correction as correction

ARMS = ("original", "weighted_current", "bounded", "temperature", "affine")
MARGIN = np.log(3.0)
CLASSES = {"ClearNoAurora", "CloudyNoAurora"}
FLAGS = prior.FLAGS

# IBR-126's recheck receipts bind each exact adjustment, prior image counts, and
# input cache to an independently replayed RGB model and old correction.
BASELINE_RECEIPTS = {
    17: "8e4febe7be5f69f5d6ade74a75868d7d4ccc5fc2cdecd6504aabc0d576356e8a",
    18: "6497b526214c4ad71dbfe10de39959ff2a723ec66463d444c5b2f3fb3d6a8a78",
    19: "1e677fcac59940aaad2e3c3e3a925760d397f5be68f6d187f83cec7375eb8649",
}


def sealed_json(path):
    raw = path.read_bytes()
    return json.loads(raw), sha256(raw).hexdigest()


def parameters(fit):
    result = {}
    for name in ("temperature", "affine"):
        arm = fit["external"][name]
        slope, intercept = arm["slope"], arm["intercept"]
        if (type(slope) not in (int, float) or type(intercept) not in (int, float)
                or not np.isfinite([slope, intercept]).all()
                or slope <= 0 or (name == "temperature" and intercept != 0)):
            raise ValueError("Invalid frozen confidence map")
        result[name] = float(slope), float(intercept)
    return result


def load_baseline(folder, seed, identity, previous, cache_sha):
    receipt, receipt_sha = sealed_json(folder / "khonet.json")
    fit, fit_sha = sealed_json(folder / "development.json")
    if (receipt_sha != BASELINE_RECEIPTS[seed] or receipt["fit"] != fit_sha
            or receipt["seed"] != seed or fit["seed"] != seed
            or receipt["model"] != identity or previous["model"] != identity
            or receipt["source"] != previous["counts"] or receipt["cache"] != cache_sha
            or receipt["archive"] != coc_kho.TAR_SHA or receipt["index"] != coc_kho.INDEX_SHA
            or receipt["primary_aperture"] != coc_external.PRIMARY
            or any(r[key] is not value for r in (receipt, fit) for key, value in FLAGS.items())
            or fit["sources"] != prior.sources()
            or fit["counts"] != sha256_file(folder / "development.jsonl")
            or receipt["counts"] != sha256_file(folder / "khonet.jsonl")):
        raise ValueError("IBR-126 baseline failed to verify")
    return (correction.Correction(**fit["head_for_external"]), fit_sha, receipt_sha,
            folder / "khonet.jsonl")


def verify_fit(fit_path, expected, fit_study, seed):
    fit, digest = sealed_json(fit_path)
    banks = fit_study / "banks" / str(seed)
    bank, bank_sha = sealed_json(banks / "external.json")
    source = fit_study / "src" / "ml" / "train"
    if (digest != expected or type(fit["seed"]) is not int or fit["seed"] != seed
            or fit["development_only"] is not True or fit["folds"] != []
            or fit["external"]["banks"] != {"external": bank_sha}
            or fit["source"] != sha256_file(source / "coc_margin_calibration.py")
            or fit["bank_source"] != sha256_file(source / "coc_calibration_bank.py")
            or bank["source"] != fit["bank_source"] or bank["role"] != "external"
            or bank["seed"] != seed or bank["transfer"] != fit["transfer"]
            or bank["plan"] != fit["plan"] or bank["split"] != fit["split"]
            or bank["bank"]["sha256"] != sha256_file(banks / "external.npz")
            or any(r[k] is not v for r in (fit, bank) for k, v in FLAGS.items())):
        raise ValueError("Invalid IBR-127 development-only fit receipt")
    return fit, digest, bank_sha


def cloud_margins(logits, prior_logits, head, maps):
    rgb, bounded_class, shift = head.predict(logits)
    visible = rgb != 2
    n = int(visible.sum())
    if not n or prior_logits.shape != logits.shape or not np.isfinite(prior_logits).all():
        raise ValueError("Invalid prior logits or empty RGB visibility")
    rgb_values, old_values = logits[visible].astype(np.float64), prior_logits[visible].astype(np.float64)
    z_rgb = rgb_values[:, 1] - rgb_values[:, 0]
    z_bounded = z_rgb + shift[visible]
    values = dict(original=z_rgb, weighted_current=old_values[:, 1] - old_values[:, 0],
                  bounded=z_bounded)
    for name, (scale, shift_map) in maps.items():
        values[name] = scale * z_bounded + shift_map
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError("Invalid confidence map output")

    signs = {arm: values[arm] > 0 for arm in ARMS}
    low = {arm: np.abs(values[arm]) < MARGIN for arm in ARMS}
    if (not np.array_equal(signs["bounded"], bounded_class[visible] == 1)
            or not np.array_equal(signs["original"], rgb[visible] == 1)
            or not np.array_equal(signs["bounded"], signs["temperature"])):
        raise ValueError("Reference or temperature pixel decisions changed")

    bounded, affine = signs["bounded"], signs["affine"]
    transition = dict(
        cloud_to_clear_low=int((bounded & ~affine & low["bounded"]).sum()),
        cloud_to_clear_high=int((bounded & ~affine & ~low["bounded"]).sum()),
        clear_to_cloud_low=int((~bounded & affine & low["bounded"]).sum()),
        clear_to_cloud_high=int((~bounded & affine & ~low["bounded"]).sum()),
    )
    return dict(
        visible=n, active_visible=int(np.count_nonzero(shift)),
        changed=int((signs["original"] != bounded).sum()),
        cloud={arm: int(signs[arm].sum()) for arm in ARMS},
        low={arm: int(low[arm].sum()) for arm in ARMS},
        zero={arm: int((values[arm] == 0).sum()) for arm in ARMS},
        probability={arm: float(expit(values[arm]).mean()) for arm in ARMS},
        affine_pixel_transitions=transition,
    )


@torch.inference_mode()
def replay(names, logits, appearance, old, head, maps, roster, reference, baseline):
    for i, (name, z, features, line) in enumerate(zip(names, logits, appearance, baseline, strict=True)):
        row = json.loads(line)
        label = roster[name]["class_in_tar"]
        old_z = old(coc_kho_intervention.assembled(z, features)).numpy()
        view = cloud_margins(z, old_z, head, maps)
        rgb, current = view["cloud"]["original"], view["cloud"]["weighted_current"]
        expected = reference[name]
        if (name != row["id"] or label != row["label"]
                or (view["visible"], rgb, current) != (
                    expected["visible"], expected["cloud"]["original"], expected["cloud"]["current"])
                or any(view[key] != row[key] for key in ("visible", "active_visible", "changed"))
                or any(view["cloud"][key] != row["cloud"][key] for key in prior.ARMS)):
            raise ValueError(f"Frozen hard pixel counts changed for {name}")
        yield dict(id=name, label=label, **view)
        if i % 2000 == 0:
            print(f"{i + 1} / {len(names)} KHOnet frames", flush=True)


def run(archive, previous, legacy, inputs, baseline, fits, fit_study, out, expected_fits):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    seeds = sorted(coc_external.TRIALS)
    if set(expected_fits) != set(seeds):
        raise ValueError("Expected one frozen fit digest for each seed")
    fit_paths = {seed: fits / str(seed) / "calibration.json" for seed in seeds}
    calibration = {seed: verify_fit(path, expected_fits[seed], fit_study, seed)
                   for seed, path in fit_paths.items()}
    if sha256_file(archive / coc_kho.ARCHIVE) != coc_kho.TAR_SHA:
        raise ValueError("KHOnet archive changed")
    roster = coc_kho.roster(archive)
    all_names = {k for k, row in roster.items() if row["class_in_tar"] in CLASSES}
    cache_first = inputs / str(seeds[0])
    names_first = None
    out.mkdir()
    receipts, checks = {}, {}
    start = monotonic()
    for seed in seeds:
        print(f"Verify inputs for seed {seed}", flush=True)
        fit, fit_sha, bank_sha = calibration[seed]
        maps = parameters(fit)
        folder = inputs / str(seed)
        previous_scores, previous_receipt = coc_kho_inputs.reference(previous, seed, roster)
        _, old, model = coc_external.load(legacy, seed)
        cache_path = folder / "receipt.json"
        cache_sha = sha256_file(cache_path)
        head, train_sha, baseline_sha, rows = load_baseline(
            baseline / str(seed), seed, model, previous_receipt, cache_sha)
        if fit["transfer"] != train_sha:
            raise ValueError("Confidence map refers to a different bounded adjustment")
        names = coc_kho_intervention.read_cache(folder, seed, model, previous_receipt)
        if len(names) != coc_kho_inputs.N or len(set(names)) != len(names) or set(names) != all_names:
            raise ValueError("Unexpected KHOnet no-aurora cohort")
        if names_first is None:
            names_first = names
        elif names != names_first:
            raise ValueError("The shared appearance cache has different ordering")
        logits = np.load(folder / "logits.npy", mmap_mode="c", allow_pickle=False)
        appearance = np.load(cache_first / "appearance.npy", mmap_mode="c", allow_pickle=False)
        grid = (len(names), coc_kho_inputs.PIXELS)
        if (logits.shape != (*grid, 3) or appearance.shape != (*grid, 6)
                or logits.dtype != np.float32 or appearance.dtype != np.float32):
            raise ValueError("Unexpected KHOnet cache dimensions")
        target = out / f"{seed}.jsonl"
        with rows.open() as stream:
            write_jsonl(target, replay(names, logits, appearance, old["weighted_current"], head,
                                       maps, roster, previous_scores, stream))
        receipts[seed] = dict(calibration=fit_sha, fit_bank=bank_sha, maps=maps, bounded_fit=train_sha,
                              bounded_receipt=baseline_sha, rgb_receipt=previous_receipt["counts"],
                              cache_receipt=cache_sha, model=model, counts=sha256_file(target))
        checks.update({fit_paths[seed]: fit_sha, cache_path: cache_sha})
        print(f"Verified seed {seed} after {monotonic() - start:.1f}s", flush=True)
    if any(sha256_file(path) != digest for path, digest in checks.items()):
        raise ValueError("An input receipt changed during the run")
    source_files = (Path(__file__), Path(summary.__file__))
    provenance = dict(
        images=len(all_names), archive=coc_kho.TAR_SHA, index=coc_kho.INDEX_SHA,
        primary_aperture=coc_external.PRIMARY, support=coc_kho_inputs.PIXELS, seeds=receipts,
        sources={**prior.sources(), **{f"eval/{p.name}": sha256_file(p) for p in source_files}},
        diagnostics_only=True, kho_fit_used=False, **FLAGS,
    )
    write_json(out / "receipt.json", provenance)
    report = summary.summarize(out, provenance, ARMS, MARGIN)
    write_json(out / "aggregate.json", report)
    print(f"Completed aggregate in {monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "previous", "legacy", "inputs", "baseline", "fits", "fit_study", "out"):
        parser.add_argument("--" + key.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--fit-digest", type=str, action="append", required=True, metavar="SEED=SHA256")
    args = vars(parser.parse_args())
    pairs = [item.split("=", 1) for item in args.pop("fit_digest")]
    args["expected_fits"] = {int(seed): digest for seed, digest in pairs}
    if len(args["expected_fits"]) != len(pairs):
        parser.error("Duplicate --fit-digest seed")
    run(**args)
