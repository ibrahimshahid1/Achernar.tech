"""Private TREx pilot review panels. Never load a model or expose class keys to readers."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ml.coc.calibration_split import calibration_split
from ml.data_pipeline.public_common import sha256_file
from ml.eval.coc_trex import PILOT, checked, nominal_slot, utc

TRAIN = "8bd0ba0a0b0ad78f15b002ffbd60321a325d0a8f0c40ba0b9486b2bd9de97720"
READERS = ("sky-a", "sky-b", "visibility-a", "visibility-b")
POINTS = tuple((x/4, y/4) for y in range(1, 4) for x in range(1, 4))


def rank(text):
    return sha256(("IBR-123/" + text).encode()).hexdigest()


def controls(root):
    """Choose three real training images per dominant class. Hide their labels."""
    rows = [json.loads(r) for r in checked(root / "records.jsonl", TRAIN).splitlines()]
    eligible = set(calibration_split(root)["samples"]["fit"])
    if len(eligible) != 645:
        raise ValueError("Unexpected development roster")
    candidates = []
    for row in rows:
        if row["sample_id"] not in eligible:
            continue
        if row["split"] != "train" or row["label_type"] != "human_partial_regions":
            raise ValueError("Not a development control")
        mask = np.array(Image.open(BytesIO(checked(root / row["mask"], row["mask_sha256"]))))
        if mask.shape != (512, 512):
            raise ValueError("Unexpected survey geometry")
        truth = ""
        for px, py in POINTS:
            x, y = round(512*px), round(512*py)
            patch = mask[y-5:y+5, x-5:x+5]
            value = int(patch[0, 0])
            truth += "SCB"[value] if value < 3 and (patch == value).all() else "?"
        candidates.append((row, truth))
    selected, groups = [], set()
    for label in "BSC":
        available = sorted(candidates, key=lambda p: (-p[1].count(label), rank(p[0]["sample_id"])))
        for _ in range(3):
            row, truth = next((r, s) for r, s in available if r["split_group"] not in groups and label in s)
            groups.add(row["split_group"])
            raw = checked(root / row["image"], row["image_sha256"])
            selected.append((dict(id=row["sample_id"], kind="control", truth=truth),
                             [None, Image.open(BytesIO(raw)).convert("RGB"), None]))
    return selected


def targets(root):
    records = json.loads(checked(root / "manifest.json", PILOT))
    index = {(r["source"], nominal_slot(utc(r["utc"]))): r for r in records}
    if len(index) != 240:
        raise ValueError("Unexpected extraction roster")
    samples = []
    for r in records:
        if nominal_slot(utc(r["utc"])) != 10:
            continue
        views = []
        for i in (1, 10, 19):
            item = index[r["source"], i]
            if item["sequence"] != r["sequence"]:
                raise ValueError("Cannot show context across a discontinuity")
            data = checked(root / item["path"], item["png_sha256"])
            image = Image.open(BytesIO(data))
            if image.size != (553, 480) or image.mode != "RGB":
                raise ValueError("Unexpected TREx image")
            views.append(image.crop((36, 0, 516, 480)))
        samples.append((dict(id=r["id"], kind="target", camera=r["camera"]), views))
    if len(samples) != 12:
        raise ValueError("Missing review target")
    for camera in sorted({s[0]["camera"] for s in samples}):
        item, views = min((s for s in samples if s[0]["kind"] == "target" and s[0]["camera"] == camera),
                          key=lambda s: rank(s[0]["id"]))
        samples.append(({**item, "kind": "repeat"}, views))
    return samples


def render(views):
    """Plot native target, fixed-gain past, focused target and future. Never feed back."""
    target = views[1]
    chart = Image.new("RGB", (1056, 360), "#151820")
    # One display transform per triplet. No per-channel equalization.
    gain = float(np.clip(205/max(1, np.percentile(np.asarray(target), 99.5)), 1, 16))
    lut = np.clip(np.arange(256)*gain, 0, 255).astype(np.uint8).tolist()*3
    chart.paste(target.resize((200, 200)), (4, 80))
    for view, side, left in zip(views, [236, 360, 236], [212, 456, 820], strict=True):
        if view is not None:
            chart.paste(view.point(lut).resize((side, side)), (left, (360-side)//2))
    draw = ImageDraw.Draw(chart)
    for px, py in POINTS:
        x, y = 456 + px*360, py*360
        draw.ellipse((x-7, y-7, x+7, y+7), outline="#ffbf48", width=1)
    return chart


HISTORY = "ca55642d41c5da8d2d5bbc64a52cdb2b0c9fc0d19fc9e083c0c7ba04fafb0b40"


def extended_views(pilot, history, samples):
    """Exploratory human context only. Average a minute of exposures to reveal faint structure."""
    prior = json.loads(checked(history / "manifest.json", HISTORY))
    records = json.loads(checked(pilot / "manifest.json", PILOT))
    sums = {}
    for r in records:
        raw = checked(pilot / r["path"], r["png_sha256"])
        frame = np.array(Image.open(BytesIO(raw)).crop((36, 0, 516, 480)), dtype=np.float32)
        if r["source"] not in sums:
            sums[r["source"]] = np.zeros_like(frame)
        sums[r["source"]] += frame/20
    series = {r["id"]: r for r in records if nominal_slot(utc(r["utc"])) == 10}
    for item, views in samples:
        name, target = item["id"], views[1]
        if item["kind"] == "control":
            entry = prior[name]
            raw = checked(history / "images" / (entry["previous_id"]+".jpg"), entry["sha256"])
            other = np.asarray(Image.open(BytesIO(raw)).convert("RGB"), dtype=np.float32)
            center = np.asarray(target, dtype=np.float32)
        else:
            current = series[name]
            station = sorted(k for k, v in series.items() if v["camera"] == current["camera"])
            # The opposite end of the sampled interval, sometimes future, is for readers only.
            remote = station[-1] if name != station[-1] else station[0]
            center, other = sums[current["source"]], sums[series[remote]["source"]]
        yield item, (target, other, center)


def enhanced(views):
    target, other, mean = views
    chart = Image.new("RGB", (1200, 400), "#151820")
    chart.paste(target.resize((190, 190)), (4, 104))
    # Common brightness transfer across both minutes, plus a grayscale contrast view.
    gain = float(np.clip(214/max(1, np.percentile(mean, 99)), 1, 24))
    for field, size, left in [(other, 296, 200), (mean, 400, 500)]:
        plot = Image.fromarray(np.clip(field*gain, 0, 255).astype(np.uint8))
        chart.paste(plot.resize((size, size)), (left, (400-size)//2))
    gray = mean @ np.array([.299, .587, .114], dtype=np.float32)
    ink = gray[gray.shape[0]//8:7*gray.shape[0]//8, gray.shape[1]//8:7*gray.shape[1]//8]
    lo, hi = np.percentile(ink, [1, 99])
    gray = np.clip((gray-lo)*(225/max(1, hi-lo))+15, 0, 255).astype(np.uint8)
    chart.paste(Image.fromarray(gray).resize((296, 296)), (903, 52))
    draw = ImageDraw.Draw(chart)
    for px, py in POINTS:
        x, y = 500 + px*400, py*400
        draw.ellipse((x-7, y-7, x+7, y+7), outline="#ffbf48", width=1)
    return chart


def build(pilot: Path, train: Path, out: Path, history: Path | None = None):
    samples = targets(pilot) + controls(train)
    if history:
        samples = list(extended_views(pilot, history, samples))
    panels = [(enhanced if history else render)(views) for _, views in samples]
    width, height = panels[0].size
    salt = "extended/" if history else ""
    out.mkdir(parents=True, exist_ok=False)
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 17)
    key = {}
    for reader in READERS:
        folder = out / reader
        folder.mkdir()
        key[reader] = {}
        order = sorted(range(len(samples)), key=lambda i: rank(f"{salt}{reader}/{i}"))
        for page in range(6):
            canvas = Image.new("RGB", (width, 4*height), "#151820")
            for slot in range(4):
                j = 4*page + slot
                token = f"{j+1:02d}"
                k = order[j]
                canvas.paste(panels[k], (0, slot*height))
                ImageDraw.Draw(canvas).text((6, 6+slot*height), token, font=font, fill="white")
                key[reader][token] = samples[k][0]
            canvas.save(folder / f"{page+1}.jpg", quality=96, subsampling=0)
    receipt = {str(p.relative_to(out)): sha256_file(p) for p in sorted(out.glob("*/*.jpg"))}
    (out / "private.json").write_text(json.dumps(dict(key=key, panels=receipt), indent=2)+"\n")
    print("Frames", Counter(r["kind"] for r, _ in samples))
    print("Development truth points", Counter("".join(r.get("truth", "") for r, _ in samples)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pilot", "train", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--history", type=Path, help="Compare a second, enhanced reader panel with indexed context")
    build(**vars(parser.parse_args()))
