"""Frozen external-camera probes. Never register a camera, issue a report or change a threshold."""
from __future__ import annotations

from pathlib import Path
import io
from statistics import median

import numpy as np
from PIL import Image
import torch

from ml.coc.checkpoint import load_checkpoint
from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_e8_summary, coc_replay, coc_sky_report
from ml.train import coc_temporal

# Full training-set fits. The trials link each head to its own base and training plan.
TRIALS = {
    17: "cfdf5ff8c714bf396615ad5736989295422bac7c4cee153e0c1d061076142cf7",
    18: "6d930e011d8418964d6c13095d0bb904a5db1487e436052df77fb55a8147f656",
    19: "b7643dcb63d57331b766907eea2aa22cd6940037bdefe390e754c619a365cd3d",
}
SIZE = coc_temporal.SIZE
PRIMARY = 48
RADII = (40, PRIMARY, 56)


def load(legacy: Path, seed: int):
    base = legacy / "e4" / f"cosine-{seed}" / "last.pt"
    controls = legacy / "ibr99" / "validation" / str(seed)
    digest = coc_e8_summary.E4_COSINE[seed]
    if sha256_file(base) != digest or sha256_file(controls / "trial.json") != TRIALS[seed]:
        raise ValueError("Unexpected external checkpoint or trial")
    model, state = load_checkpoint(base)
    if state["size"] != SIZE:
        raise ValueError("Unexpected model resolution")
    trial, heads = coc_replay.load_controls(
        controls, seed, None, digest, ["weighted_current", "weighted_temporal"]
    )
    return model, heads, dict(seed=seed, base=digest, trial=TRIALS[seed], heads=trial["heads"])


def decode(raw: bytes, size: tuple[int, int], fmt: str):
    """Native RGB, centered inscribed square, PIL bilinear. No exposure adjustment."""
    with Image.open(io.BytesIO(raw)) as image:
        if image.format != fmt or image.mode != "RGB" or image.size != size:
            raise ValueError("Unexpected source format or geometry")
        w, h = size
        side = min(w, h)
        left, top = (w-side)//2, (h-side)//2
        square = image.crop((left, top, left+side, top+side))
        rgb = square.resize((SIZE, SIZE), Image.Resampling.BILINEAR)
        return torch.from_numpy(np.array(rgb, dtype=np.float32).transpose(2, 0, 1) / 255).contiguous()


def disk(radius: int):
    # Sensitivity apertures only. These are intentionally absent from REGISTERED_AREA.
    if radius not in RADII:
        raise ValueError("Unknown aperture")
    y, x = np.indices((SIZE, SIZE)) - (SIZE-1)/2
    return x*x + y*y <= radius**2


APERTURES = {str(radius): disk(radius) for radius in RADII}


def counts(original, **alternatives):
    """Match the frozen grid's hard argmax (first logit wins ties) and RGB-only veto."""
    if any(not coc_sky_report.finite_logits(z, (3, SIZE, SIZE))
           for z in (original, *alternatives.values())):
        raise ValueError("Invalid external logits")
    scores = original.numpy()
    visible = scores[2] <= np.maximum(scores[0], scores[1])
    cloud = {name: z[1].numpy() > z[0].numpy()
             for name, z in dict(original=original, **alternatives).items()}
    result = {}
    for name, aperture in APERTURES.items():
        keep = visible & aperture
        result[name] = dict(support=int(aperture.sum()), visible=int(keep.sum()),
                            cloud={arm: int((keep & mask).sum()) for arm, mask in cloud.items()})
    return result


def ensemble(views):
    """Median fractions over three distinct, complete seed outputs. Never pool pixels."""
    if set(views) != set(TRIALS):
        raise ValueError("Missing model seed")
    names = set(views[17]["cloud"])
    for view in views.values():
        if (set(view["cloud"]) != names or not 0 <= view["visible"] <= view["support"]
                or view["support"] != views[17]["support"]
                or any(not 0 <= value <= view["visible"] for value in view["cloud"].values())):
            raise ValueError("Inconsistent diagnostic counts")
    return {name: median(view["cloud"][name] / view["visible"] for view in views.values())
            if all(view["visible"] for view in views.values()) else None for name in sorted(names)}


@torch.inference_mode()
def current(model, heads, rgb):
    original = model(rgb)
    corrected = coc_sky_report.current_only(heads["weighted_current"], rgb, original)
    if corrected is None:
        raise ValueError("Frozen single-frame head failed")
    return original, corrected
