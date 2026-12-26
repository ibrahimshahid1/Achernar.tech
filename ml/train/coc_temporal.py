"""E7 past-only detector heads on a frozen RGB segmenter.

History is an input only. The predictor never needs a preceding label or a
future exposure. Only the E7 benchmark uses the read-only publisher index.
"""
from __future__ import annotations

import hashlib
import io
import json
import sqlite3

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ml.coc import IGNORE_INDEX
from ml.coc.data import asset
from ml.data_pipeline.lenghu_bulk_dataset import filename_timestamp
from ml.eval.coc_e5 import FIT_PIXELS

MAX_AGE = 1500
SIZE = 128
EPOCHS = 12
BATCH = 8192
CURRENT = 9
CHANNELS = CURRENT + 12


def preceding(index, name):
    """Take the immediate predecessor first, then test eligibility. Never search past a gap."""
    now = filename_timestamp(name)
    if not index.execute("SELECT 1 FROM members WHERE kind='image' AND source_id=?", (name,)).fetchone():
        return None
    row = index.execute(
        "SELECT source_id FROM members WHERE kind='image' AND source_id>=? AND source_id<? "
        "ORDER BY source_id DESC LIMIT 1", (name[:10] + "-", name)).fetchone()
    if not row:
        return None
    previous = row[0]
    elapsed = int((now - filename_timestamp(previous)).total_seconds())
    if not 0 < elapsed <= MAX_AGE:
        return None
    masks = dict(index.execute("SELECT sample_id, mask_id FROM geometry WHERE sample_id IN (?, ?)",
                               (name, previous)))
    if not masks.get(name) or masks[name] != masks.get(previous):
        return None
    return previous, elapsed, masks[name]


def check_history(root, database, fit, validation, expected_sha256):
    """Validate the entire frozen roster before opening any historical JPEG."""
    raw = (root / "manifest.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Unknown history manifest")
    records = json.loads(raw)
    dates, groups = {}, {}
    names = set()
    for role, data in (("fit", fit), ("validation", validation)):
        for r in data.records:
            name = r["sample_id"]
            day = filename_timestamp(name).date()
            # Several neighboring dates can belong to one conservative episode.
            # Keep that whole episode together while pairing only within a date.
            group = r["split_group"]
            if (name in names or dates.setdefault(day, group) != group
                    or groups.setdefault(group, role) != role):
                raise ValueError("Duplicate or cross-role target date")
            names.add(name)
    if set(records) != names:
        raise ValueError("Temporal roster differs from the frozen split")
    conn = sqlite3.connect(database.resolve(strict=True).as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        for name, row in records.items():
            expected = preceding(conn, name)
            supplied = None if row is None else (row["previous_id"], row["seconds"], row["mask_id"])
            if supplied != expected:
                raise ValueError(f"History identity or availability changed for {name}")
    finally:
        conn.close()
    return records


def previous_rgb(root, row):
    path = asset(root, "images/" + row["previous_id"] + ".jpg")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != row["sha256"]:
        raise ValueError("Previous frame checksum mismatch")
    with Image.open(io.BytesIO(raw)) as f:
        if f.format != "JPEG" or f.size != (512, 512):
            raise ValueError("Expected the native 512 camera JPEG")
        image = f.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BILINEAR)
        return torch.from_numpy(np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.).contiguous()


def _mean(x, size):
    return F.avg_pool2d(x, size, stride=1, padding=size//2, count_include_pad=False)


def _appearance(image):
    luma = (image * image.new_tensor([.299, .587, .114])[None, :, None, None]).sum(1, keepdim=True)
    detail = luma - _mean(luma, 5)
    texture = _mean(detail.square(), 9).sqrt()
    return luma, detail, texture


def features(current, scores, prior, prior_scores, age):
    """Return BCHW features. The first three channels are the current logits."""
    gray, detail, texture = _appearance(current)
    past, prior_detail, prior_texture = _appearance(prior)
    difference = gray - past
    # Low contrast patches should not appear perfectly correlated due to rounding.
    correlation = _mean(detail * prior_detail, 9) / (texture * prior_texture + 1e-5)
    elapsed = (age / MAX_AGE).view(-1, 1, 1, 1).expand_as(gray)
    return torch.cat((scores, current, detail, texture, _mean(gray, 9),
                      prior_scores, prior, difference, difference.abs(), prior_texture,
                      _mean(difference.abs(), 9), correlation, elapsed), dim=1)


@torch.no_grad()
def batches(data, model, root, records, *, mirrored=False):
    """Missing pairs use the current image as a placeholder and bypass the head."""
    for batch in DataLoader(data, batch_size=16, shuffle=False):
        current = batch["image"]
        rows = [records[k] for k in batch["sample_id"]]
        prior = torch.stack([previous_rgb(root, row) if row else image
                             for image, row in zip(current, rows, strict=True)])
        age = torch.tensor([row["seconds"] if row else 0 for row in rows], dtype=torch.float32)
        scores = model(current)
        past = model(prior)
        x = features(current, scores, prior, past, age)
        # Reflect the aligned map and the JPEG together. This preserves their
        # marginal distribution and removes the correct left/right registration.
        wrong = features(current, scores, prior.flip(-1), past.flip(-1), age) if mirrored else None
        yield batch, x, age, wrong


def training_samples(data, model, root, records):
    """Only eligible fitting images contribute labeled coordinates to either head."""
    generator = torch.Generator().manual_seed(94)
    samples, targets = [], []
    for batch, x, age, _ in batches(data, model, root, records):
        mask = batch["mask"]
        keep = ((mask != IGNORE_INDEX) & (age[:, None, None] > 0)
                & (torch.rand(mask.shape, generator=generator) < .25))
        samples.append(x.permute(0, 2, 3, 1)[keep])
        targets.append(mask[keep])
    pixels, truth = torch.cat(samples), torch.cat(targets)
    if not torch.isfinite(pixels).all() or (torch.bincount(truth, minlength=3) == 0).any():
        raise ValueError("Invalid temporal training support")
    return pixels, truth


class ResidualHead(nn.Module):
    """Pixelwise logit correction with a current-only matched control."""

    def __init__(self, temporal):
        super().__init__()
        self.temporal = temporal
        self.register_buffer("mean", torch.zeros(CHANNELS))
        self.register_buffer("scale", torch.ones(CHANNELS))
        self.layers = nn.Sequential(nn.Linear(CHANNELS, 24), nn.ReLU(), nn.Linear(24, 3))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def normalize(self, pixels):
        normalized = (pixels - self.mean) / self.scale
        if not self.temporal:
            normalized[..., CURRENT:] = 0
        return normalized

    def forward(self, pixels):
        return pixels[..., :3] + self.layers(self.normalize(pixels))


def fit_head(pixels, truth, seed, *, temporal):
    """Fit paired heads for a fixed budget. No validation-based choices."""
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    head = ResidualHead(temporal)
    head.mean.copy_(pixels.mean(0))
    head.scale.copy_(pixels.std(0, unbiased=False).clamp_min(.001))
    weights = torch.tensor(FIT_PIXELS[SIZE], dtype=torch.float32).rsqrt()
    optimizer = torch.optim.AdamW(head.parameters(), lr=.003, weight_decay=.0001)
    history = []
    for _ in range(EPOCHS):
        total = 0.
        for index in torch.randperm(len(truth), generator=generator).split(BATCH):
            x = pixels[index]
            optimizer.zero_grad(set_to_none=True)
            delta = head.layers(head.normalize(x))
            loss = F.cross_entropy(x[:, :3]+delta, truth[index], weight=weights) + .01*delta.square().mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite temporal objective")
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(index)
        history.append(total / len(truth))
    return head.eval(), history


@torch.no_grad()
def predict(x, age, mirrored, single, temporal):
    """All alternatives fall back to the original model without a usable pair."""
    baseline = x[:, :3]
    valid = ((age > 0) & (age <= MAX_AGE))[:, None, None, None]

    def apply(head, values):
        return head(values.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

    arms = {"current": apply(single, x), "temporal": apply(temporal, x),
            "reflected": apply(temporal, mirrored),
            "average": .75*baseline + .25*x[:, CURRENT:CURRENT+3]}
    return {"original": baseline, **{key: torch.where(valid, z, baseline) for key, z in arms.items()}}
