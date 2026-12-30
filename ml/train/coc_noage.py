"""Matched E8 fits with and without explicit elapsed time. Development research only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval import coc_e8 as e8, coc_external as external, coc_replay as replay
from ml.eval import coc_trex_timing as frozen
from ml.train import coc_folds as folds, coc_nested as nested, coc_residual as residual, coc_temporal as temporal


class NoAge(residual.Head):
    """Keep E8 initialization, width and optimizer. Discard the clock at the boundary."""

    def __init__(self):
        super().__init__("temporal")

    def normalize(self, pixels):
        z = super().normalize(pixels)
        z[..., -1] = 0.
        return z


def without_clock(pixels):
    if pixels.ndim != 2 or pixels.shape[1] != temporal.CHANNELS:
        raise ValueError("Expected the 21 E8 features")
    values = pixels.clone()
    values[:, -1] = 0.
    return values


def matched_fit(pixels, truth, counts, seed):
    # Every active fitting sample has a real, eligible predecessor. Both
    # fits see the same ordered pixels and labels, including obstruction.
    if not ((pixels[:, -1] > 0) & (pixels[:, -1] <= 1)).all():
        raise ValueError("Missing or expired fit history")
    clock, first = residual.fit(pixels, truth, counts, seed, "temporal", "weighted")
    plain, second = residual.fit(without_clock(pixels), truth, counts, seed, "temporal", "weighted")
    head = NoAge().eval()
    head.load_state_dict(plain.state_dict())
    # Also remove the unused column from the serialized function. The
    # zero feature during training produces no gradient in this column.
    with torch.no_grad():
        head.layers[0].weight[:, -1].zero_()
        x = pixels[:4096]
        if (not torch.equal(head(x), plain(without_clock(x)))
                or not torch.equal(clock.mean[:-1], head.mean[:-1])
                or not torch.equal(clock.scale[:-1], head.scale[:-1])):
            raise ValueError("The non-clock feature path changed")
    return dict(clock=clock, noage=head), dict(clock=first, noage=second)


def sources():
    return {Path(p).name: sha256_file(p) for p in
            (__file__, temporal.__file__, residual.__file__, folds.__file__, e8.__file__)}


def load(folder, seed, fold=None, *, arm="noage"):
    """Load only a completed paired study. Never expose a report or an installed model."""
    folder = Path(folder)
    path = folder / "heads.pt"
    meta = json.loads((folder / "receipt.json").read_text())
    if (seed not in external.TRIALS or arm not in ("clock", "noage")
            or (fold is not None and (type(fold) is not int or fold not in range(folds.FOLDS)))
            or meta["seed"] != seed or meta["fold"] != fold or meta["plan"] != e8.PLAN_SHA
            or meta["manifest"] != e8.MANIFEST_SHA or meta["sources"] != sources()
            or meta["heads"] != sha256_file(path) or meta["final_test_used"] is not False
            or meta["runtime_eligible"] is not False or meta["registered"] != frozen.REGISTERED
            or (fold is None and (meta["trial"] != external.TRIALS[seed]
                                  or meta["base"] != external.coc_e8_summary.E4_COSINE[seed]))):
        raise ValueError("Unexpected no-age model receipt")
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = NoAge() if arm == "noage" else residual.Head("temporal")
    model.load_state_dict(state[arm])
    if (any(not torch.isfinite(v).all() for v in model.state_dict().values())
            or (model.scale <= 0).any() or (arm == "noage" and
            (model.layers[0].weight[:, -1].count_nonzero() or model.mean[-1] != 0))):
        raise ValueError("Invalid learned parameters or clock leakage")
    return model.eval()


def train(fit, legacy, database, registered, out, seed, fold=None):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    if out.exists():
        raise FileExistsError(out)
    source, runs = legacy / "ibr94-source", legacy / "ibr99"
    if sha256_file(registered) != frozen.REGISTERED:
        raise ValueError("Wrong registered development replay")
    rows, _, history = nested.context(fit, source, database)
    if fold is None:
        names = [r["sample_id"] for r in rows]
        model, _, identity = external.load(legacy, seed)
        checkpoint, expected = identity["base"], external.TRIALS[seed]
        counts = e8.coc_e5.FIT_PIXELS[temporal.SIZE]
        folder = runs / "validation" / str(seed)  # Published full-fit metadata and weights only.
    else:
        split = folds.partition(fit, fold)
        names = split["fit"]
        model, counts, checkpoint = e8.fold_model(runs, split, seed)
        folder = runs / "cv" / f"{seed}-{fold}"
        expected = json.loads(registered.read_text())["trials"][folder.name]
    if sha256_file(folder / "trial.json") != expected:
        raise ValueError("Changed E8 trial")
    meta, controls = replay.load_controls(folder, seed, fold, checkpoint, ("weighted_temporal",))
    data = folds.dataset(fit, names)
    if (len(names) != meta["fit_images"] or counts != meta["fit_counts"]
            or counts != data.pixel_counts_by_image().sum(0).tolist()):
        raise ValueError("Training support changed")
    selected, samples = residual.selection(names), {}
    print(seed, fold, "extracting", len(names), flush=True)
    residual.collect(samples, selected, temporal.batches(data, model, source, history))
    pixels, truth = residual.assemble(samples, selected)
    del samples
    prior = controls["weighted_temporal"]
    support = torch.bincount(truth, minlength=3).tolist()
    if (support != meta["fit_pixels"] or not torch.allclose(pixels.mean(0), prior.mean, atol=2e-6)
            or not torch.allclose(pixels.std(0, unbiased=False).clamp_min(.001), prior.scale, atol=2e-6)):
        raise ValueError("Frozen pixel draw or normalization changed")
    print(seed, fold, "matched", support, flush=True)
    heads, curves = matched_fit(pixels, truth, counts, seed)
    delta = max(abs(x-y) for x, y in zip(meta["curves"]["weighted_temporal"], curves["clock"], strict=True))
    out.mkdir(parents=True, exist_ok=False)
    path = out / "heads.pt"
    torch.save({k: v.state_dict() for k, v in heads.items()}, path)
    write_json(out / "receipt.json", dict(
        seed=seed, fold=fold, trial=expected, base=checkpoint, heads=sha256_file(path),
        fit_counts=counts, fit_pixels=support, fit_images=len(names), ordered_names=folds.fingerprint(names),
        fit_pairs=sum(history[k] is not None for k in names), plan=e8.PLAN_SHA, manifest=e8.MANIFEST_SHA,
        registered=frozen.REGISTERED, sources=sources(), torch=str(torch.__version__),
        curves=curves, max_abs_loss_delta_to_archived_clock=delta,
        runtime_eligible=False, final_test_used=False))
    load(out, seed, fold)
    print(seed, fold, "verified", delta, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("fit", "legacy", "database", "registered", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=external.TRIALS, required=True)
    parser.add_argument("--fold", type=int, choices=range(folds.FOLDS))
    train(**vars(parser.parse_args()))
