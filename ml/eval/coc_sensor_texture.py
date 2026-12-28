"""Development-only test of coherent sensor-plane texture for obstruction review.

Use the same nested episode exclusions, provable target and withheld budget as
coc_obstruction_screen. No label or reviewer mask enters feature extraction.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_obstruction_screen as obs, coc_risk as risk, coc_risk_inputs as inputs
from ml.eval import coc_sky_replay as replay, coc_sky_report as sky
from ml.train import coc_folds as folds, coc_nested as nested, coc_temporal as temporal

APPEARANCE = ("brightness", "contrast", "chroma", "highlight", "detail", "local_p90")
PERSISTENCE = ("fixed_fine", "fixed_coarse", "agreement", "persistent_area")
ARMS = ("fraction", "rgb", "appearance", "eligible_only", "routed_current", "persistence")


def detail(gray, n):
    return gray - F.avg_pool2d(gray[None], n, 1, n//2)[0]


def fixed_detail(x, y, active):
    """Local correlation at zero shift versus nearby lags on a common interior.

    A persistent patch can be part of a fixed foreground, a nearly stationary
    sky, or a lens artifact. The predictor has no causal interpretation.
    """
    def avg(a):
        return F.avg_pool2d(a[None], 9, 1, 4)[0]

    def correlate(a, b):
        return avg(a*b) / ((avg(a*a)*avg(b*b)).sqrt()+.25)

    zero = correlate(x, y)
    others = [correlate(x, y.roll(s, d)) for d in (0, 1) for s in (-3, 3)]
    contrast = (zero-torch.stack(others).mean(0))[active]
    return float(contrast.mean()), float(zero[active].mean()), float((contrast > .30).float().mean())


def image_features(now, previous, expected, roi, link=None):
    """Missing or unreliable history contributes no temporal values."""
    if not sky.verified_area(now, roi) or not sky.base.valid(now.rgb):
        raise ValueError("Expected a verified camera and exposure")
    y = (now.rgb * now.rgb.new_tensor([.299, .587, .114])[:, None, None]).sum(0)
    # The largest radius is four for the detail operator, four for the
    # correlation window and three for its lag. Keep full support for each.
    active = (F.avg_pool2d(roi.active.float()[None], 23, 1, 11)[0] >= .99999)
    if int(active.sum()) < 256:
        raise ValueError("Insufficient interior area")
    color = now.rgb[:, active]
    intensity = y[active]
    fine = (detail(y, 5)*255).clamp(-20, 20)
    appearance = [float(intensity.mean()), float(intensity.std()),
                  float((color.amax(0)-color.amin(0)).mean()),
                  float((intensity > .85).float().mean()), float(fine[active].abs().mean()),
                  float(torch.quantile(fine[active].abs(), .90))]
    status = sky.verified_reason(now, previous, expected, link)
    paired = None
    if status == "paired":
        other = (previous.rgb * y.new_tensor([.299, .587, .114])[:, None, None]).sum(0)
        corr, agreement, fraction = fixed_detail(fine, (detail(other, 5)*255).clamp(-20, 20), active)
        coarse = fixed_detail((detail(y, 9)*255).clamp(-20, 20), (detail(other, 9)*255).clamp(-20, 20),
                              active)[0]
        paired = [corr, coarse, agreement, fraction]
    return dict(appearance=appearance, persistence=paired, status=status)


def extract(human, source, database):
    roster, _, history = nested.context(human, source, database)
    assignments, masks = inputs.geometry(database, history)
    data = folds.dataset(human, [r["sample_id"] for r in roster])
    features = {}
    for item, current_record in zip(data, data.records, strict=True):
        name = item["sample_id"]
        mask = assignments[name]
        if mask is None:
            continue
        record = history[name]
        prior = temporal.previous_rgb(source, record) if record else None
        now, previous, expected = replay.metadata(name, item["image"], prior, record, mask)
        roi = sky.CameraMask(now.camera, mask, masks[mask])
        link = replay.reference(human, source, current_record, record, mask)
        features[name] = image_features(now, previous, expected, roi, link)
    return features


def matrix(rows, features):
    present = np.stack([features[r["name"]]["appearance"] for r in rows])
    prior = [features[r["name"]]["persistence"] for r in rows]
    live = np.array([p is not None for p in prior], dtype=bool)
    history = np.array([p if p is not None else [0.]*len(PERSISTENCE) for p in prior])
    x = np.stack([r["x"] for r in rows])
    return dict(rgb=x, appearance=np.column_stack((x, present)),
                eligible_only=np.column_stack((x, present, live.astype(float))),
                routed_current=np.column_stack((x, present)),
                persistence=np.column_stack((x, present, history))), live


def trial(train, test, features, seed, fold):
    if ({r["group"] for r in train} & {r["group"] for r in test}
            or len({r["name"] for r in train+test}) != len(train)+len(test)):
        raise ValueError("Fold overlap")
    eligible = [r for r in train if r["x"] is not None]
    out = [r for r in test if r["x"] is not None]
    train_x, paired = matrix(eligible, features)
    test_x, valid = matrix(out, features)
    labels = np.array([r["gate"] for r in eligible])
    fitted, cuts, scores = {}, {}, {}
    calibration = {}
    for name in ARMS:
        if name == "fraction":
            calibration[name] = train_x["rgb"][:, 2]
            scores[name] = test_x["rgb"][:, 2]
        else:
            keep = labels != "ambiguous"
            separate = name in ("routed_current", "persistence")
            if separate:
                keep &= paired
            y = labels[keep] == "high"
            if set(y) != {True, False}:
                if not separate:
                    raise ValueError("Missing training class")
                # Insufficient support for a history model. Use appearance only.
                calibration[name], scores[name] = calibration["appearance"], scores["appearance"]
                fitted[name] = None
            else:
                model = risk.logistic(train_x[name][keep], y)
                fitted[name] = dict(model=model, positives=int(y.sum()), n=int(keep.sum()))
                calibration[name] = obs.predict(train_x[name], model)
                scores[name] = obs.predict(test_x[name], model)
                if separate:
                    calibration[name][~paired] = calibration["appearance"][~paired]
                    scores[name][~valid] = scores["appearance"][~valid]
        cuts[name] = risk.threshold(calibration[name], obs.BUDGET)
    # Keep the RGB target count for all retrospective comparisons.
    count = int((scores["rgb"] > cuts["rgb"]).sum())
    ranks = {k: set(risk.ordered(score, [r["name"] for r in out])[:count]) for k, score in scores.items()}
    ix = {r["name"]: i for i, r in enumerate(out)}
    rows = []
    for r in test:
        name = r["name"]
        i = ix.get(name)
        values = None if i is None else {k: float(v[i]) for k, v in scores.items()}
        flags = list(ARMS) if values is None else [k for k, v in values.items() if v > cuts[k]]
        rows.append(dict(name=name, group=r["group"], gate=r["gate"], seed=seed, fold=fold, scores=values,
                         flagged=flags, matched=[k for k in ARMS if i in ranks[k]]))
    return rows, dict(seed=seed, fold=fold, fits=fitted, cuts=cuts)


def study(human, source, database, runs):
    torch.set_num_threads(1)
    features = extract(human, source, database)
    blocks, hashes = obs.crossfits(human, source, database, runs)
    results, models = [], []
    for training, test, seed, fold in blocks:
        rows, spec = trial(training, test, features, seed, fold)
        results.extend(rows)
        models.append(spec)
    return dict(dev_only=True, runtime_eligible=False, final_test_used=False, inputs=hashes, fits=models,
                code={Path(k).name: sha256_file(Path(k)) for k in
                      (__file__, sky.__file__, replay.__file__, obs.__file__, sky.evidence.__file__)},
                arms=ARMS, columns=list(obs.FEATURES+APPEARANCE+PERSISTENCE),
                history=dict(Counter(r["status"] for r in features.values())),
                prospective=obs.summary(results, arms=ARMS), matched=obs.summary(results, "matched", ARMS),
                changes={a+"_vs_"+b: obs.evidence(results, a, b)
                         for a, b in (("appearance", "rgb"), ("persistence", "appearance"),
                                      ("persistence", "fraction"), ("eligible_only", "appearance"),
                                      ("routed_current", "appearance"), ("persistence", "routed_current"),
                                      ("persistence", "eligible_only"))}, features=features, rows=results)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("human", "source", "database", "runs", "out"):
        cli.add_argument("--"+name, type=Path, required=True)
    args = cli.parse_args()
    result = study(args.human, args.source, args.database, args.runs)
    with args.out.open("x") as f:
        json.dump(result, f, allow_nan=False, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
