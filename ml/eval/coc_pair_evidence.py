"""Check an ordered public capture pair independently of its displayed metadata.

A trusted ingestion record must bind both payloads before images are handed
to callers. A check computed from the alleged predecessor itself proves
nothing about its lineage. A valid linkage cannot rule out duplicate content
captured twice, so a second test asks whether the images differ by a simple
resampling and camera-response change.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from ml.eval import coc_guarded as base


def pixels(rgb):
    return hashlib.sha256(rgb.detach().contiguous().numpy().astype("<f4", copy=False).tobytes()).hexdigest()


def decode(raw, expected):
    """Apply the exact E7 public preprocessing to the indexed image bytes."""
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Unverified exposure bytes")
    with Image.open(io.BytesIO(raw)) as im:
        if im.size != (512, 512) or im.format not in ("JPEG", "PNG"):
            raise ValueError("Expected 512-square public camera image")
        resized = im.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)
        return torch.from_numpy(np.asarray(resized, dtype=np.float32).transpose(2, 0, 1)/255.).contiguous()


@dataclass(frozen=True)
class Capture:
    identifier: str
    camera: str
    geometry: str
    timestamp: str
    pixel_digest: str

    @classmethod
    def from_index(cls, identifier, camera, geometry, timestamp, raw, expected):
        return cls(identifier, camera, geometry, timestamp.isoformat(), pixels(decode(raw, expected)))

    def matches(self, exposure):
        return (isinstance(exposure, base.Exposure)
                and (self.identifier, self.camera, self.geometry)
                == (exposure.identifier, exposure.camera, exposure.geometry)
                and hasattr(exposure.captured, "isoformat")
                and self.timestamp == exposure.captured.isoformat()
                and base.valid(exposure.rgb) and self.pixel_digest == pixels(exposure.rgb))


@dataclass(frozen=True)
class Link:
    now: Capture
    previous: Capture

    def matches(self, now, previous):
        return (isinstance(self.now, Capture) and isinstance(self.previous, Capture)
                and self.now.matches(now) and self.previous.matches(previous))


def response_distance(current, previous):
    """Upper residual in intensity levels after fitting a camera response.

    In each channel fit an illumination plane, response curve and local
    translations in a single linear solve. A bilinear subpixel copy is a
    weighted sum of neighbors. This fit intentionally allows more changes
    than that and can therefore also veto a truly stationary scene.
    """
    values = F.avg_pool2d(torch.stack((current, previous)), 5, 1, 2).detach().numpy()
    y, x = np.indices((128, 128)) - 63.5
    disk = x*x+y*y <= 45**2
    i, j = np.nonzero(disk)
    residuals = []
    for a, b in zip(*values, strict=True):
        u, v = a[i, j], b[i, j]
        keep = (u > 4/255) & (u < 251/255) & (v > 4/255) & (v < 251/255)
        if keep.sum() < 512:
            return None
        u, v, ii, jj = u[keep], v[keep], i[keep], j[keep]
        basis = [np.ones_like(u), u, np.sqrt(u), u**2, x[ii, jj]/45, y[ii, jj]/45]
        basis.extend(a[ii+dy, jj+dx]-u for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dx or dy)
        design = np.column_stack(basis)
        good = np.ones(len(u), dtype=bool)
        for _ in range(3):
            solution = np.linalg.lstsq(design[good], v[good], rcond=1.e-6)[0]
            error = np.abs(v - design @ solution)
            good = error <= np.quantile(error, .8)
        residuals.append(float(np.quantile(error, .95))*255.)
    return max(residuals)
