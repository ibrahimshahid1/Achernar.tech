"""E8 controlled interventions on the E7 past-only residual detector.

The frozen E7 implementation and its published source receipts stay intact.
All inputs are from the development roster. Heads are research artifacts.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from ml.coc import IGNORE_INDEX
from ml.train import coc_temporal as e7


INPUTS = ("scores", "current", "temporal")
WEIGHTS = ("weighted", "equal")
CONTROLS = ("reflected", "shifted", "duplicate")


def selection(names):
    """Reproduce E7's sample stream by ID even if inference runs fold by fold."""
    if len(names) != len(set(names)):
        raise ValueError("Repeated training image")
    g = torch.Generator().manual_seed(94)
    return {k: torch.rand(e7.SIZE, e7.SIZE, generator=g) < .25 for k in names}


def collect(samples, chosen, batches):
    for batch, x, age, _ in batches:
        for i, name in enumerate(batch["sample_id"]):
            if name not in chosen or name in samples:
                raise ValueError("Unexpected or duplicate training sample")
            mask = batch["mask"][i]
            keep = chosen[name] & (mask != IGNORE_INDEX) & (age[i] > 0) & (age[i] <= e7.MAX_AGE)
            samples[name] = x[i].permute(1, 2, 0)[keep], mask[keep]


def assemble(samples, chosen):
    if not chosen or samples.keys() != chosen.keys():
        raise ValueError("Incomplete feature bank")
    pixels, truth = (torch.cat([samples[k][i] for k in chosen]) for i in (0, 1))
    if (pixels.shape != (len(truth), e7.CHANNELS) or not torch.isfinite(pixels).all()
            or torch.unique(truth).tolist() != [0, 1, 2]):
        raise ValueError("Invalid fitting support")
    return pixels, truth


class Head(e7.ResidualHead):
    def __init__(self, inputs):
        if inputs not in INPUTS:
            raise ValueError("Unknown residual input")
        super().__init__(temporal=inputs == "temporal")
        self.inputs = inputs

    def normalize(self, pixels):
        x = super().normalize(pixels)
        if self.inputs == "scores":
            x[..., 3:] = 0
        return x


def fit(pixels, truth, counts, seed, inputs, weighting):
    """Hold initialization, pixel order and optimization fixed across comparisons."""
    if weighting not in WEIGHTS or len(counts) != 3 or min(counts) <= 0:
        raise ValueError("Invalid weighting")
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    head = Head(inputs)
    head.mean.copy_(pixels.mean(0))
    head.scale.copy_(pixels.std(0, unbiased=False).clamp_min(.001))
    weights = torch.tensor(counts, dtype=torch.float32).rsqrt() if weighting == "weighted" else None
    opt = torch.optim.AdamW(head.parameters(), lr=.003, weight_decay=.0001)
    history = []
    for _ in range(e7.EPOCHS):
        total = 0.
        for idx in torch.randperm(len(truth), generator=generator).split(e7.BATCH):
            x = pixels[idx]
            opt.zero_grad(set_to_none=True)
            correction = head.layers(head.normalize(x))
            loss = F.cross_entropy(x[:, :3]+correction, truth[idx], weight=weights)
            loss = loss + .01 * correction.square().mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite objective")
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            total += loss.item() * len(idx)
        history.append(total / len(truth))
    return head.eval(), history


def history_control(x, age, control):
    """Perturb history only. Recompute all joint features at the original age."""
    now, scores = x[:, 3:6], x[:, :3]
    previous = x[:, e7.CURRENT+3:e7.CURRENT+6]
    past_scores = x[:, e7.CURRENT:e7.CURRENT+3]
    if control == "duplicate":
        previous, past_scores = now, scores
    elif control == "reflected":
        previous, past_scores = previous.flip(-1), past_scores.flip(-1)
    elif control == "shifted":
        def shift(a):
            return F.pad(a, (8, 0, 0, 0), mode="reflect")[..., :-8]
        previous, past_scores = shift(previous), shift(past_scores)
    else:
        raise ValueError("Unknown history control")
    return e7.features(now, scores, previous, past_scores, age)


@torch.no_grad()
def predict(x, age, heads):
    """Preserve original logits on every absent or expired history."""
    active = ((age > 0) & (age <= e7.MAX_AGE))[:, None, None, None]
    base = x[:, :3]

    def apply(head, values):
        z = head(values.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return torch.where(active, z, base)

    yield "original", base
    for name, head in heads.items():
        yield name, apply(head, x)
    for name in CONTROLS:
        yield name, apply(heads["weighted_temporal"], history_control(x, age, name))
