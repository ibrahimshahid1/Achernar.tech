"""Sensitivity of frozen E8 sky decisions to translation of a prior image.

This is an offline raster experiment on existing development pairs. A shift
of the camera through a three-dimensional scene need not be a raster shift.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

from ml.eval import coc_e8 as e8, coc_e8_summary as summary, coc_guarded, coc_integrity, coc_replay
from ml.train import coc_temporal as e7


REFERENCES = coc_integrity.REFERENCES
SHIFTS = {"clean": (0, 0), "horizontal": (1, 0), "diagonal": (-2, 1), "interior": (0, 0)}
RAW = {k: "routed_"+k if k != "clean" else REFERENCES[2] for k in SHIFTS}
ALIGNED = {k: "routed_registered_"+k for k in SHIFTS}
NAMES = (*REFERENCES, *tuple(RAW.values())[1:], *ALIGNED.values())
DEPENDENCIES = (("guard", coc_guarded.__file__), ("integrity", coc_integrity.__file__))
OFFSETS = tuple((dx, dy) for dy in range(-2, 3) for dx in range(-2, 3))
OUTER = np.array([i for i in range(16) if i not in (5, 6, 9, 10)])
QUADRANTS = OUTER//8*2+(OUTER % 4)//2


def translate(image, dx, dy):
    """Translate RGB by integer pixels with reflection only at uncovered edges."""
    if (dx, dy) not in OFFSETS or type(dx) is not int or type(dy) is not int:
        raise ValueError("Invalid trial offset")
    if not (dx or dy):
        return image
    return F.pad(image, (2, 2, 2, 2), mode="reflect")[..., 2-dy:130-dy, 2-dx:130-dx].contiguous()


def _tiles(detail, dx, dy):
    # All candidate offsets use the same central 120×120 support. No
    # reflected pixels enter either 5×5 detail operator in this window.
    field = detail[4-dy:124-dy, 4-dx:124-dx]
    tiles = field.reshape(4, 30, 4, 30).transpose(0, 2, 1, 3).reshape(16, 900)[OUTER]
    return tiles-tiles.mean(-1, keepdims=True)


def estimate(current, prior):
    """Infer a correction from the images alone, after verifying pair metadata."""
    if not coc_guarded.valid(current) or not coc_guarded.valid(prior):
        raise ValueError("Expected two 128-square normalized CPU images")
    luma = (torch.stack([current, prior])*current.new_tensor([.299, .587, .114])[None, :, None, None]).sum(1)
    detail = ((luma-F.avg_pool2d(luma[:, None], 5, 1, 2)[:, 0])*255).clamp(-12, 12).detach().numpy()
    a = _tiles(detail[0], 0, 0)
    b = np.stack([_tiles(detail[1], dx, dy) for dx, dy in OFFSETS])
    aa, bb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    corr = (a*b).sum(-1)/np.maximum(aa*bb, 1e-6)
    corr[:, aa < 30] = -1.
    corr[bb < 30] = -1.
    best = np.argmax(corr, axis=0)
    second, highest = np.partition(corr, -2, axis=0)[-2:]
    voters = (highest >= .60) & (highest-second >= .04)
    index, votes = Counter(best[voters]).most_common(1)[0] if voters.any() else (0, 0)
    count = int(voters.sum())
    quadrants = len(set(QUADRANTS[voters & (best == index)]))
    supported = votes >= 4 and 4*votes >= 3*count and quadrants >= 3
    dx, dy = OFFSETS[index] if supported else (0, 0)
    return dict(dx=dx, dy=dy, votes=votes, count=count, quadrants=quadrants, supported=supported)


def register(current, prior):
    decision = estimate(current, prior)
    return translate(prior, decision["dx"], decision["dy"]), decision


def scenarios(prior):
    """The last control keeps the outer image still and perturbs the center."""
    yield "clean", prior
    yield "horizontal", translate(prior, *SHIFTS["horizontal"])
    diagonal = translate(prior, *SHIFTS["diagonal"])
    yield "diagonal", diagonal
    axis = torch.arange(e7.SIZE)-(e7.SIZE-1)/2
    radius = torch.hypot(axis[:, None], axis[None, :])
    weight = ((46.-radius)/14).clamp(0., 1.)
    yield "interior", torch.lerp(prior, diagonal, weight)


def duplicate_test(image):
    moved = translate(image, 1, 0)
    restored, decision = register(image, moved)
    return dict(decision=decision, original=coc_integrity.screen(image, image),
                moved=coc_integrity.screen(image, moved), restored=coc_integrity.screen(image, restored))

@torch.inference_mode()
def replay(data, human, source, history, model, folder, seed, fold, checkpoint):
    report, heads = coc_replay.load_controls(folder, seed, fold, checkpoint, ("weighted_temporal",))
    head = heads["weighted_temporal"]
    frames = []
    for batch, x, age, targets in coc_replay.native_batches(data, human, source, history, model, report["frames"]):
        now, original = batch["image"], x[:, :3]
        previous = x[:, e7.CURRENT+3:e7.CURRENT+6]
        annotated, items = [], []
        for i, (_, ref, keep, truth) in enumerate(targets):
            z = coc_replay.native_scores(original, i, keep)
            obstruction = coc_replay.checked_counts(z, truth, ref["counts"]["original"])
            annotated.append((keep, truth, obstruction))
            items.append(dict(ref, counts={k: ref["counts"][k] for k in REFERENCES}, offsets={},
                              duplicate=duplicate_test(now[i]) if ref["age"] else None))

        def classify(past, key, *, baseline=False):
            features = x if baseline else e7.features(now, original, past, model(past), age)
            logits = head(features.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            for i, item in enumerate(items):
                counts = item["counts"]
                if item["age"]:
                    keep, truth, fixed = annotated[i]
                    z = coc_replay.native_scores(logits, i, keep)
                    prediction = e8.classify(z, truth, fixed)[1]
                else:
                    prediction = counts["original"]
                if baseline and prediction != counts[key]:
                    raise ValueError("Original history failed to reproduce")
                counts[key] = prediction

        for label, past in scenarios(previous):
            aligned = []
            for i, item in enumerate(items):
                corrected, decision = register(now[i], past[i]) if item["age"] else (past[i], None)
                item["offsets"][label] = decision
                aligned.append(corrected)
            classify(past, RAW[label], baseline=label == "clean")
            classify(torch.stack(aligned), ALIGNED[label])
        for item in items:
            summary.verify_counts(item, NAMES)
        frames.extend(items)
    return frames


def study(human, source, database, controls, runs, seed):
    coc_replay.run_trial(human, source, database, controls, runs, seed, name="motion", study_file=__file__,
                         replay=replay, dependencies=DEPENDENCIES)


def diagnostics(_report, frames, history):
    errors = {k: Counter() for k in SHIFTS}
    duplicates = Counter()
    for views in zip(*frames, strict=True):
        row = views[0]
        decisions = row["offsets"]
        repeat = row["duplicate"]
        if set(decisions) != set(SHIFTS) or any(
                v["offsets"] != decisions or v["duplicate"] != repeat for v in views):
            raise ValueError("Inconsistent image-only decisions")
        missing = history[row["name"]] is None
        if missing != (repeat is None):
            raise ValueError("Changed history status")
        if not missing:
            duplicates["pairs"] += 1
            for name in ("original", "moved", "restored"):
                if repeat[name] is None:
                    duplicates[name+"_undetected"] += 1
        for k, (dx, dy) in SHIFTS.items():
            result = decisions[k]
            if missing != (result is None):
                raise ValueError("Missing motion record")
            if missing:
                errors[k]["missing"] += 1
                continue
            offset = result["dx"], result["dy"]
            if offset not in OFFSETS or (not result["supported"] and offset != (0, 0)):
                raise ValueError("Invalid correction")
            if offset == (0, 0) and any(v["counts"][RAW[k]] != v["counts"][ALIGNED[k]] for v in views):
                raise ValueError("Stationary image changed prediction")
            errors[k]["supported" if result["supported"] else "no_consensus"] += 1
            if offset == (-dx, -dy):
                errors[k]["expected"] += 1
            else:
                errors[k]["uncorrected" if offset == (0, 0) else "incorrect"] += 1
    return dict(registration=errors, duplicate=duplicates)


def assess(human, source, runs):
    pairs = [(ALIGNED[k], RAW[k]) for k in SHIFTS]
    pairs.extend((ALIGNED[k], RAW["clean"]) for k in SHIFTS if k != "clean")
    coc_replay.assess(human, source, runs, name="motion", study_file=__file__, references=REFERENCES,
                      names=NAMES, pairs=pairs, diagnostics=diagnostics, dependencies=DEPENDENCIES)


if __name__ == "__main__":
    coc_replay.cli(__doc__, study, assess)
