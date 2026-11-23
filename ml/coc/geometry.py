"""Explicit offline view-geometry experiments; never changes a bundle's contract.

Tiles preserve square source geometry. Overlaps are averaged as logits on the
native image grid before argmax, so an ROI pixel contributes exactly once.
Letterbox padding is cropped out before any summary or evaluation.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image

GEOMETRY_VERSION = "coc-view-geometry-v1"
MODES = ("square", "letterbox", "tiles")


def read_rgb(path):
    with Image.open(path) as source:
        if source.mode not in {"RGB", "RGBA", "L", "P"}:
            raise ValueError("Provide a rendered 8-bit image, not sensor ADU")
        if source.getexif().get(274, 1) != 1:
            raise ValueError("Apply and record EXIF orientation before inference")
        return np.asarray(source.convert("RGB")).copy()


def make_plan(width, height, size, mode="tiles"):
    if mode not in MODES:
        raise ValueError("Unknown geometry mode")
    if any(type(x) is not int or x < 1 for x in (width, height, size)):
        raise ValueError("Geometry dimensions must be positive integers")
    views = []
    if mode == "tiles":
        side, length = min(width, height), max(width, height)
        # At most half a tile between starts; includes both ends and all pixels.
        count = max(1, math.ceil((length - side) / max(1, side / 2)) + 1)
        if count > 256:
            raise ValueError("Image aspect ratio requires too many tiles")
        starts = sorted({round(x) for x in np.linspace(0, length - side, count)})
        for start in starts:
            x, y = (start, 0) if width >= height else (0, start)
            views.append({"crop": [x, y, x + side, y + side], "content": [0, 0, size, size]})
    else:
        scaled_w, scaled_h = size, size
        if mode == "letterbox":
            scale = size / max(width, height)
            scaled_w, scaled_h = max(1, round(width * scale)), max(1, round(height * scale))
        x, y = (size - scaled_w) // 2, (size - scaled_h) // 2
        views.append({"crop": [0, 0, width, height], "content": [x, y, x + scaled_w, y + scaled_h]})
    return {"version": GEOMETRY_VERSION, "mode": mode, "source_size": [width, height],
            "size": size, "views": views, "padding_rgb": [0, 0, 0],
            "image_resize": "Pillow bilinear uint8", "logit_resize": "Pillow bilinear float32",
            "overlap_fusion": "arithmetic mean native-grid logits before argmax",
            "summary_grid": "native image pixels; padding excluded; overlap counted once",
            "bundle_preprocessing_override": mode != "square", "runtime_eligible": False}


def _validate_plan(plan):
    expected = make_plan(*plan["source_size"], plan["size"], plan["mode"])
    if plan != expected:
        raise ValueError("Geometry plan differs from the versioned transform")


def prepare_views(rgb, plan):
    _validate_plan(plan)
    w, h = plan["source_size"]
    if np.asarray(rgb).dtype != np.uint8 or rgb.shape != (h, w, 3):
        raise ValueError("Expected native RGB uint8 matching the geometry plan")
    source = Image.fromarray(rgb)
    images = []
    for view in plan["views"]:
        left, top, right, bottom = view["content"]
        canvas = Image.new("RGB", (plan["size"], plan["size"]), tuple(plan["padding_rgb"]))
        crop = source.crop(view["crop"]).resize((right - left, bottom - top), Image.Resampling.BILINEAR)
        canvas.paste(crop, (left, top))
        images.append(np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1) / 255)
    return np.ascontiguousarray(np.stack(images))


def reconstruct_logits(logits, plan):
    _validate_plan(plan)
    size = plan["size"]
    logits = np.asarray(logits)
    if (logits.dtype != np.float32 or logits.shape != (len(plan["views"]), 3, size, size)
            or not np.isfinite(logits).all()):
        raise ValueError("Expected finite logits matching every planned view")
    w, h = plan["source_size"]
    total = np.zeros((3, h, w), np.float32)
    counts = np.zeros((h, w), np.uint16)
    for values, view in zip(logits, plan["views"]):
        x0, y0, x1, y1 = view["crop"]
        left, top, right, bottom = view["content"]
        for c in range(3):
            plane = Image.fromarray(values[c, top:bottom, left:right].astype(np.float32))
            total[c, y0:y1, x0:x1] += np.asarray(plane.resize((x1 - x0, y1 - y0), Image.Resampling.BILINEAR))
        counts[y0:y1, x0:x1] += 1
    if not counts.all():
        raise ValueError("Geometry plan leaves uncovered source pixels")
    return total / counts[None]


def infer_views(rgb, size, forward, mode="tiles", batch_size=8):
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Batch size must be positive")
    plan = make_plan(rgb.shape[1], rgb.shape[0], size, mode)
    images = prepare_views(rgb, plan)
    outputs = []
    for start in range(0, len(images), batch_size):
        result = np.asarray(forward(images[start:start + batch_size]))
        if result.shape != (min(batch_size, len(images) - start), 3, size, size):
            raise ValueError("Model returned unexpected view geometry")
        outputs.append(result)
    return reconstruct_logits(np.concatenate(outputs), plan), plan, images
