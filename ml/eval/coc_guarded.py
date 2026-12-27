"""Offline E8 cloud/sky inference with a fixed native obstruction mask.

Only for the public 512-square development camera. The caller supplies the
immediately preceding frame and the identity from its ordered capture index.
There is deliberately no history search, confidence conversion or device API.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import torch

from ml.eval import coc_native, coc_temporal_gate
from ml.train import coc_temporal as e7


@dataclass(frozen=True)
class Exposure:
    identifier: str
    camera: str
    geometry: str
    captured: datetime
    rgb: torch.Tensor  # normalized 3x128x128 CPU RGB, matching E7 preprocessing


def valid(x):
    return (isinstance(x, torch.Tensor) and x.dtype == torch.float32 and x.device.type == "cpu"
            and x.shape == (3, e7.SIZE, e7.SIZE) and bool(((x >= 0) & (x <= 1)).all()))


def eligibility(now, previous, predecessor_id):
    """Return the reason and age. A zero age always uses the original frame alone."""
    if not valid(now.rgb):
        raise ValueError("Invalid current RGB frame")
    if previous is None:
        return "missing", 0.
    if not predecessor_id or not now.identifier or previous.identifier != predecessor_id:
        return "unverified_order", 0.
    if not now.camera or not now.geometry or (now.camera, now.geometry) != (previous.camera, previous.geometry):
        return "incompatible_camera", 0.
    if (not isinstance(now.captured, datetime) or not isinstance(previous.captured, datetime)
            or now.captured.utcoffset() != previous.captured.utcoffset()
            or now.captured.date() != previous.captured.date()):
        return "incompatible_clock", 0.
    age = (now.captured-previous.captured).total_seconds()
    if not 0 < age <= e7.MAX_AGE:
        return "invalid_age", 0.
    if not valid(previous.rgb):
        return "invalid_history", 0.
    if now.identifier == previous.identifier or torch.equal(now.rgb, previous.rgb):
        return "duplicate", 0.
    return "paired", age


@torch.inference_mode()
def classify_batch(model, head, pairs):
    """Score up to 16 (current, preceding, expected ID) triples at native size.

    Use the original batch shape to reproduce E8 counts. A different batch
    shape may round near ties differently even on the same CPU.
    """
    if not 1 <= len(pairs) <= 16:
        raise ValueError("Expected one E8 inference batch")
    checks = [eligibility(*pair) for pair in pairs]
    if model.training or head.training or not getattr(head, "temporal", False):
        raise ValueError("Expected evaluation-mode RGB model and temporal head")
    rgb = torch.stack([pair[0].rgb for pair in pairs])
    logits = model(rgb)
    if logits.shape != rgb.shape or not torch.isfinite(logits).all():
        raise ValueError("Invalid current logits")
    original = coc_native.project(logits, (512, 512), "bilinear")
    if not any(age for status, age in checks):
        return [(image.argmax(0), status) for image, (status, _) in zip(original, checks, strict=True)]
    prior = torch.stack([previous.rgb if age else now.rgb
                         for (now, previous, _), (_, age) in zip(pairs, checks, strict=True)])
    scores = model(prior)
    if scores.shape != logits.shape:
        raise ValueError("Invalid history score dimensions")
    ages = torch.tensor([age for status, age in checks], dtype=torch.float32)
    x = e7.features(rgb, logits, prior, scores, ages)
    refined = head(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
    if refined.shape != logits.shape:
        raise ValueError("Invalid temporal score dimensions")
    native = coc_native.project(refined, (512, 512), "bilinear")
    output = []
    for i, (status, age) in enumerate(checks):
        if age and not torch.isfinite(scores[i]).all():
            status = "invalid_history_scores"
        elif age and not torch.isfinite(native[i]).all():
            status = "invalid_temporal_scores"
        labels = (coc_temporal_gate.route(original[i], native[i]) if status == "paired"
                  else original[i].argmax(0))
        output.append((labels, status))
    return output


def classify(model, head, now, previous=None, *, predecessor_id=None):
    """Return native hard labels and a history diagnostic. No previous label is read."""
    return classify_batch(model, head, [(now, previous, predecessor_id)])[0]
