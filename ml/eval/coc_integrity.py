"""Development-only robustness to re-encoded or displaced cloud history.

No tuning or training. Check the E8 baseline, then change only history
pixels. Synthetic replays inherit the genuine age and availability.
"""
from __future__ import annotations

from collections import Counter
from io import BytesIO

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from ml.coc.data import asset
from ml.eval import coc_e8 as e8, coc_e8_summary as summary, coc_guarded, coc_replay
from ml.train import coc_temporal as e7


CHALLENGES = ("genuine", "jpeg55", "jpeg85", "offset", "translated")
REFERENCES = ("original", "routed_weighted_current", "routed_weighted_temporal")
NAMES = (*REFERENCES, *("routed_"+k for k in CHALLENGES[1:]),
         *("routed_screened_"+k for k in CHALLENGES))


def screen(current, previous):
    """Return a reason to decline history on normalized 128-square RGB.

    This additional check assumes acquisition metadata were already verified.
    It cannot establish that the capture is genuine, aligned or fresh.
    """
    if not coc_guarded.valid(current) or not coc_guarded.valid(previous):
        raise ValueError("Expected normalized CPU exposures")
    luma = (torch.stack((current, previous)) * current.new_tensor(
        [.299, .587, .114])[None, :, None, None]).sum(1)
    valid = (luma[0] > .015) & (luma[0] < .985)
    if valid.sum() < 1024:
        return "insufficient_pixels"
    delta = (luma[0]-luma[1])[valid] * 255.
    if torch.quantile((delta-delta.median()).abs(), .95) <= 1.5:
        return "near_duplicate"
    return None


def screened_pair(now, previous, predecessor_id):
    """Prepare a pair for coc_guarded.classify_batch and report any bypass."""
    reason, age = coc_guarded.eligibility(now, previous, predecessor_id)
    if age:
        reason = screen(now.rgb, previous.rgb) or reason
    return ((now, previous if reason == "paired" else None, predecessor_id), reason)


def reencode(native, quality):
    if native.size != (512, 512) or native.mode != "RGB":
        raise ValueError("Expected native RGB")
    buffer = BytesIO()
    native.save(buffer, "JPEG", quality=quality)
    buffer.seek(0)
    with Image.open(buffer) as f:
        small = f.convert("RGB").resize((e7.SIZE, e7.SIZE), Image.Resampling.BILINEAR)
        return torch.from_numpy(np.asarray(small, dtype=np.float32).transpose(2, 0, 1)/255.).contiguous()


def perturbations(current, prior, native):
    """Change only the previous tensor. The 1-pixel shift is at model scale."""
    yield "genuine", prior
    for q in (55, 85):
        yield f"jpeg{q}", torch.stack([reencode(im, q) for im in native])
    yield "offset", (current+3./255.).clamp_max(1.)
    yield "translated", F.pad(prior, (1, 0, 0, 0), mode="reflect")[..., :-1]


@torch.inference_mode()
def replay(data, human, source, history, model, folder, seed, fold, checkpoint):
    report, heads = coc_replay.load_controls(folder, seed, fold, checkpoint, ("weighted_temporal",))
    head = heads["weighted_temporal"]
    frames = []
    for batch, x, age, targets in coc_replay.native_batches(data, human, source, history, model, report["frames"]):
        now, original = batch["image"], x[:, :3]
        previous = x[:, e7.CURRENT+3:e7.CURRENT+6]
        native, annotated, items = [], [], []
        for i, (record, ref, keep, truth) in enumerate(targets):
            with Image.open(asset(human, record["image"])) as image:
                native.append(image.convert("RGB"))
            z = coc_replay.native_scores(original, i, keep)
            obstruction = coc_replay.checked_counts(z, truth, ref["counts"]["original"])
            annotated.append((keep, truth, obstruction))
            items.append(dict(ref, counts={k: ref["counts"][k] for k in REFERENCES}, rejected={}))
        for k, past in perturbations(now, previous, native):
            features = x if k == "genuine" else e7.features(now, original, past, model(past), age)
            logits = head(features.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            for i, item in enumerate(items):
                keep, truth, frozen = annotated[i]
                counts = item["counts"]
                if item["age"]:
                    reason = screen(now[i], past[i])
                    z = coc_replay.native_scores(logits, i, keep)
                    prediction = e8.classify(z, truth, frozen)[1]
                else:
                    reason, prediction = "missing", counts["original"]
                if k == "genuine":
                    if prediction != counts["routed_weighted_temporal"]:
                        raise ValueError("Genuine history failed to reproduce")
                else:
                    counts["routed_"+k] = prediction
                item["rejected"][k] = reason
                counts["routed_screened_"+k] = counts["original"] if reason else prediction
        for item in items:
            summary.verify_counts(item, NAMES)
        frames.extend(items)
    return frames


def study(human, source, database, controls, runs, seed):
    coc_replay.run_trial(human, source, database, controls, runs, seed,
                         name="integrity", study_file=__file__, replay=replay,
                         dependencies=(("guard", coc_guarded.__file__),))


def diagnostics(_report, frames, history):
    rejection = {k: Counter() for k in CHALLENGES}
    for trials in zip(*frames, strict=True):
        first = trials[0]
        reasons = first["rejected"]
        if set(reasons) != set(CHALLENGES) or any(row["rejected"] != reasons for row in trials):
            raise ValueError("Incomplete or inconsistent history decisions across seeds")
        for k in CHALLENGES:
            reason = reasons[k]
            if reason not in (None, "missing", "near_duplicate", "insufficient_pixels"):
                raise ValueError("Unknown integrity decision")
            if (reason == "missing") != (history[first["name"]] is None):
                raise ValueError("Changed availability")
            rejection[k][reason or "accepted"] += 1
            raw = "routed_weighted_temporal" if k == "genuine" else "routed_"+k
            arm = "original" if reason else raw
            if any(row["counts"]["routed_screened_"+k] != row["counts"][arm] for row in trials):
                raise ValueError("Incorrect screen fallback")
    return {"integrity": rejection}


def assess(human, source, runs):
    pairs = [("routed_screened_"+k, "routed_weighted_temporal" if k == "genuine" else "routed_"+k)
             for k in CHALLENGES]
    pairs.append(("routed_screened_genuine", "routed_weighted_current"))
    coc_replay.assess(human, source, runs, name="integrity", study_file=__file__,
                      references=REFERENCES, names=NAMES, pairs=pairs, diagnostics=diagnostics,
                      dependencies=(("guard", coc_guarded.__file__),))


if __name__ == "__main__":
    coc_replay.cli(__doc__, study, assess)
