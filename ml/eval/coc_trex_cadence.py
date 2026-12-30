"""Exploratory transfer checks. Counterfactual age and duplicate controls are never routed."""
from __future__ import annotations

import argparse
from collections import defaultdict
from io import BytesIO
import json
from pathlib import Path
from statistics import median

import numpy as np
from PIL import Image
import torch

from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval import coc_external as external, coc_integrity as integrity, coc_trex_replay as replay
from ml.eval.coc_trex import PILOT, checked


def residual(a, b):
    """Match the frozen first content test on two grids, in 8-bit brightness levels."""
    luma = (torch.stack((a, b))*a.new_tensor([.299, .587, .114])[None, :, None, None]).sum(1)
    keep = (luma[0] > .015) & (luma[0] < .985)
    if keep.sum() < 1024:
        raise ValueError("Insufficient pixels in cadence probe")
    delta = (luma[0] - luma[1])[keep] * 255
    return float(torch.quantile((delta-delta.median()).abs(), .95))


def native(pilot, record):
    raw = checked(pilot / record["path"], record["png_sha256"])
    with Image.open(BytesIO(raw)) as im:
        return torch.from_numpy(np.asarray(im.crop((36, 0, 516, 480)), dtype=np.float32)
                                .transpose(2, 0, 1) / 255).contiguous()


def effects(previous):
    """Quantify separate age, input, and head changes on the same 06:20 targets."""
    def delta(a, b):
        return median(100*abs(r[a]-r[b]) for r in previous)
    return dict(pairs=len(previous), lag_difference_pp=delta("real_long", "real_short"),
                age_only_long_pixels_pp=delta("real_long", "long_at_short_age"),
                pixels_only_short_age_pp=delta("long_at_short_age", "real_short"),
                age_only_short_pixels_pp=delta("short_at_long_age", "real_short"),
                pixels_only_long_age_pp=delta("real_long", "short_at_long_age"),
                short_vs_duplicate_pp=delta("real_short", "duplicate_at_short"),
                long_vs_duplicate_pp=delta("real_long", "duplicate_at_long"),
                duplicate_short_vs_current_pp=delta("duplicate_at_short", "current"))


@torch.inference_mode()
def run(pilot, legacy, reference, out):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    records = json.loads(checked(pilot / "manifest.json", PILOT))
    lookup = {r["id"]: r for r in records}
    frames, _ = replay.captures(pilot, records)
    schedules = replay.schedule(records)
    result = json.loads(reference.read_text())
    if (result["manifest"] != PILOT or result["code"] != sha256_file(replay.__file__)
            or result["common"] != sha256_file(external.__file__)):
        raise ValueError("Changed replay")
    ref = {k: {r["id"]: r for r in rows} for k, rows in result["rows"].items()}
    stats = {}
    for key, roster in schedules.items():
        deltas = defaultdict(list)
        for name, prev in roster.items():
            if not prev:
                continue
            a, b = frames[name].rgb, frames[prev].rgb
            small = residual(a, b)
            veto = integrity.screen(a, b)
            if (veto == "near_duplicate") != (small <= 1.5):
                raise ValueError("Failed to reproduce first image screen")
            full = residual(native(pilot, lookup[name]), native(pilot, lookup[prev]))
            deltas[frames[name].camera].append((full, small))
        stats[key] = {cam: dict(pairs=len(v), native_median=float(np.median(v, axis=0)[0]),
                                model_median=float(np.median(v, axis=0)[1]),
                                native_le_1p5=sum(a <= 1.5 for a, b in v),
                                model_le_1p5=sum(b <= 1.5 for a, b in v))
                      for cam, v in deltas.items()}

    targets = {name: (schedules["immediate"][name], prior)
               for name, prior in schedules["lag1200_probe"].items() if schedules["immediate"][name]}
    counts = {name: {} for name in targets}
    for seed in external.TRIALS:
        model, heads, identity = external.load(legacy, seed)
        if identity not in result["models"]:
            raise ValueError("Unexpected seed")
        logits = {}
        ids = set(targets) | {v for pair in targets.values() for v in pair}
        for name in sorted(ids):
            base, current = external.current(model, heads, frames[name].rgb[None])
            logits[name] = base[0], current[0]
        for name, (short, long) in targets.items():
            now = frames[name]
            base, single = logits[name]
            def prediction(pixel_source, clock_source):
                age = (now.captured - frames[clock_source].captured).total_seconds()
                return replay.probe(heads["weighted_temporal"], now.rgb, base,
                                    frames[pixel_source].rgb, logits[pixel_source][0], age)
            views = external.counts(base, current=single,
                                    real_short=prediction(short, short), real_long=prediction(long, long),
                                    short_at_long_age=prediction(short, long),
                                    long_at_short_age=prediction(long, short),
                                    duplicate_at_short=prediction(name, short),
                                    duplicate_at_long=prediction(name, long))
            counts[name][seed] = views[str(external.PRIMARY)]
    by_station = defaultdict(list)
    for name, views in counts.items():
        scores = external.ensemble(views)
        if (None in scores.values()
                or scores["real_short"] != ref["immediate"][name]["scores"]["temporal"]
                or scores["real_long"] != ref["lag1200_probe"][name]["scores"]["temporal"]
                or scores["current"] != ref["immediate"][name]["scores"]["current"]):
            raise ValueError("Unpaired cadence probe")
        by_station[frames[name].camera].append(scores)
    write_json(out, dict(exploratory=True, runtime_eligible=False, reference=sha256_file(reference),
                         code=sha256_file(__file__), residuals=stats,
                         median_absolute_changes={k: effects(v) for k, v in by_station.items()},
                         targets={name: external.ensemble(row) for name, row in counts.items()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pilot", "legacy", "reference", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    run(**vars(parser.parse_args()))
