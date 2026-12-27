"""Freeze E8 camera fractions before analyzing incomplete human coverage.

The two sky estimates share the original obstruction mask. Keep hard
producer-grid classifications and count the exact number of native labels
in each cell. No interpolation, threshold change or runtime override.
"""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import torch

from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_area_bounds as bounds
from ml.eval import coc_replay as replay
from ml.eval import coc_risk_inputs as inputs
from ml.train import coc_folds as folds


def fractions(active, observed, original, current, temporal):
    if (
        active.ndim != 2
        or active.dtype != torch.bool
        or not active.any()
        or observed.dtype != torch.bool
        or observed.shape != tuple(4 * d for d in active.shape)
        or any(
            v.shape != (3, *active.shape) or not torch.isfinite(v).all() for v in (original, current, temporal)
        )
    ):
        raise ValueError("Invalid footprints or predictions")
    mass = observed.reshape(active.shape[0], 4, active.shape[1], 4).sum((1, 3))
    visible = active & (original.argmax(0) != 2)
    first = visible & (current[:2].argmax(0) == 1)
    second = visible & (temporal[:2].argmax(0) == 1)

    def totals(w):
        return dict(
            support=int(w[active].sum()),
            visible=int(w[visible].sum()),
            current=int(w[first].sum()),
            temporal=int(w[second].sum()),
        )

    return dict(camera=totals(torch.ones_like(mass)), labelled=totals(mass))


def validate(row, view, area):
    f = row["camera"]
    if (view is None) != (area is None) or (f is None) != (area is None):
        raise ValueError("Missing camera reference")
    if view is None:
        return
    camera = view["camera"]
    n = camera["visible"]
    if (
        camera["support"] != f["support"]
        or n != f["support"] - f["blocked"]
        or view["labelled"]["support"] != sum(area["counts"])
        or camera["support"] * 16 != area["support"]
        or (
            n
            and (
                camera["temporal"] != f["cloud"]
                or abs(camera["temporal"] - camera["current"]) / n != f["features"]["fraction_difference"]
            )
        )
    ):
        raise ValueError("Original producer coverage changed")


@torch.no_grad()
def compare(
    data, human, source, history, model, folder, seed, fold, checkpoint, *, reference, assignments, masks
):
    report, heads = replay.load_controls(folder, seed, fold, checkpoint, [inputs.CURRENT, inputs.TEMPORAL])
    rows = []
    for _, x, ages, entries in replay.native_batches(data, human, source, history, model, report["frames"]):
        scores = replay.control_scores(x, ages, heads)
        for i, (_, r, keep, truth) in enumerate(entries):
            name = r["name"]
            old, area = reference[name]
            if any(old[k] != r[k] for k in ("group", "name", "age")) or assignments[name] != old["mask"]:
                raise ValueError("Camera identity or age changed")
            blocked = None
            for method, key in zip(
                (inputs.BASE, inputs.CURRENT, inputs.TEMPORAL), inputs.REFERENCES, strict=True
            ):
                native = replay.native_scores(scores[method], i, keep)
                blocked = replay.checked_counts(native, truth, r["counts"][key], blocked)
            view = None
            if old["mask"] is not None:
                mask = masks[old["mask"]]
                view = fractions(
                    mask, keep, *(scores[k][i] for k in (inputs.BASE, inputs.CURRENT, inputs.TEMPORAL))
                )
                inside = mask.repeat_interleave(4, 0).repeat_interleave(4, 1)[keep]
                counts = torch.bincount(torch.as_tensor(truth, dtype=torch.long)[inside], minlength=3).tolist()
                if counts != area["counts"]:
                    raise ValueError("Changed annotations")
            validate(old, view, area)
            rows.append(
                dict(
                    name=name,
                    group=r["group"],
                    age=r["age"],
                    view=view,
                    counts=area["counts"] if area else None,
                )
            )
    return rows


def sources():
    return replay.source_receipt(__file__, [("area", bounds.__file__), ("inputs", inputs.__file__)])


def references(runs, seed):
    path = runs / f"area-{seed}.json"
    p = inputs.single_run(runs, seed, None)
    raw = json.loads(path.read_bytes())
    earlier = json.loads(p.read_bytes())
    if (
        raw["source"] != sha256_file(Path(bounds.__file__))
        or raw["original"] != sha256_file(p)
        or raw["seed"] != seed
        or raw["runtime_eligible"] is not False
        or raw["final_test_used"] is not False
        or earlier["versions"] != inputs.versions()
        or earlier["seed"] != seed
        or earlier["pair"] is not None
        or earlier["runtime_eligible"] is not False
        or earlier["final_test_used"] is not False
    ):
        raise ValueError("Unknown area reference")
    records = {v["name"]: v for b in earlier["groups"] for v in b["frames"]}
    annotations = {v["name"]: v for group in raw["frames"].values() for v in group}
    if (
        len(records) != 795
        or records.keys() != annotations.keys()
        or any(r["group"] != annotations[name]["group"] for name, r in records.items())
    ):
        raise ValueError("Unexpected area roster")
    return {name: (r, annotations[name]["area"]) for name, r in records.items()}


def evaluate(human, source, database, runs, controls, seed):
    _, _, history = inputs.nested.context(human, source, database)
    assignments, masks = inputs.geometry(database, history)
    replay.run_trial(
        human,
        source,
        database,
        controls,
        runs,
        seed,
        name="camera",
        study_file=__file__,
        replay=partial(compare, reference=references(runs, seed), assignments=assignments, masks=masks),
        dependencies=[("area", bounds.__file__), ("inputs", inputs.__file__)],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("human", "source", "database", "runs", "controls"):
        cli.add_argument("--" + arg, type=Path, required=True)
    cli.add_argument("--seed", type=int, choices=folds.SEEDS, required=True)
    evaluate(**vars(cli.parse_args()))
