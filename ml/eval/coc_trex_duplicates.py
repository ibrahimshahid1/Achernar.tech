"""Measure coherent change in the private TREx pilot without models or routing.

Image evidence alone cannot prove new capture, clear sky or cloud motion. The
central aperture is a sensitivity region, with no camera registration or mask.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
import torch

from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval import coc_external as external, coc_integrity as integrity, coc_trex as trex
from ml.eval import coc_trex_replay as replay

SIDE = 480
TILE = 16
RADIUS = 180
MIN_LEVEL = 255 * .015
MAX_LEVEL = 255 * .985
TILE_CHANGE = .75  # Levels in native 8-bit luma, with support in each quadrant.
PATCH = 6  # Connected tiles of the same sign, to suppress isolated differences.
SHIFT_LIMIT = 3  # Pixels per axis, at native resolution.
GAIN_RANGE = (.75, 1.25)
OFFSET_LIMIT = 24  # Luma levels.
WEIGHTS = np.array([.299, .587, .114], dtype=np.float32)
Y, X = np.indices((SIDE, SIDE), dtype=np.float32)
CENTRE = (SIDE - 1) / 2
APERTURE = (X - CENTRE)**2 + (Y - CENTRE)**2 <= RADIUS**2
FIT_PIXELS = APERTURE & (X % 5 == 2) & (Y % 5 == 2)
FITY, FITX = Y[FIT_PIXELS], X[FIT_PIXELS]
ONES = np.ones(FITX.shape, dtype=np.float32)
ADJACENCY = ndimage.generate_binary_structure(2, 1)
ANCHOR_SLOTS = (0, 5, 10, 15)
NEGATIVES = {
    "exact", "png", "jpeg55", "jpeg85", "noise3", "noise8", "gain_offset", "shift",
    "combined", "local_gain", "defocus",
}
POSITIVES = {"veil2", "veil6", "veil12", "veil6_noise3"}


def native_frame(pilot, row):
    """Verify both delivered bytes and the decoded raster before cropping."""
    with Image.open(BytesIO(trex.checked(pilot / row["path"], row["png_sha256"]))) as im:
        if im.format != "PNG" or im.mode != "RGB" or im.size != (553, SIDE):
            raise ValueError("Unexpected TREx pilot frame")
        rgb = np.array(im)
    if sha256(rgb.tobytes()).hexdigest() != row["rgb_sha256"]:
        raise ValueError("Decoded TREx raster disagrees with manifest")
    return rgb[:, 36:516]


def model_grid(rgb):
    image = Image.fromarray(rgb).resize((external.SIZE, external.SIZE), Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(image, dtype=np.float32).transpose(2, 0, 1) / 255).contiguous()


def luma(rgb):
    return np.einsum("...c,c->...", rgb, WEIGHTS)


def shift_fit(target, previous):
    """Fit one bounded affine response and translation from sampled, blurred luma."""
    smooth = ndimage.gaussian_filter(previous, 1.1)
    target = ndimage.gaussian_filter(target, 1.1)[FIT_PIXELS]
    gy, gx = np.gradient(smooth)
    gain, offset, dy, dx = 1., 0., 0., 0.
    for _ in range(6):
        coords = [FITY - dy, FITX - dx]
        value = ndimage.map_coordinates(smooth, coords, order=1, prefilter=False)
        grad_y = ndimage.map_coordinates(gy, coords, order=1, prefilter=False)
        grad_x = ndimage.map_coordinates(gx, coords, order=1, prefilter=False)
        fit_valid = ((target > MIN_LEVEL) & (target < MAX_LEVEL)
                     & (value > MIN_LEVEL) & (value < MAX_LEVEL))
        if int(fit_valid.sum()) < 256:
            return None
        error = target - (gain * value + offset)
        # Bounded Huber influence prevents a large bright transient from steering
        # the fitted response and warp as strongly as ordinary least squares.
        sample_error = error[fit_valid]
        cutoff = np.clip(2.5 * np.median(np.abs(sample_error)), .75, 3.)
        weights = np.sqrt(cutoff / np.maximum(cutoff, np.abs(sample_error)))
        design = np.stack((value, ONES, -gain * grad_y, -gain * grad_x), axis=1)[fit_valid]
        steps, _, rank, _ = np.linalg.lstsq(design * weights[:, None], sample_error * weights, rcond=1e-5)
        if rank < 4:
            return None
        gain = float(np.clip(gain + steps[0], *GAIN_RANGE))
        offset = float(np.clip(offset + steps[1], -OFFSET_LIMIT, OFFSET_LIMIT))
        dy = float(np.clip(dy + steps[2], -SHIFT_LIMIT, SHIFT_LIMIT))
        dx = float(np.clip(dx + steps[3], -SHIFT_LIMIT, SHIFT_LIMIT))
        if np.max(np.abs(steps)) < .01:
            break
    bounded = (abs(dx) == SHIFT_LIMIT or abs(dy) == SHIFT_LIMIT
               or abs(offset) == OFFSET_LIMIT or gain in GAIN_RANGE)
    return gain, offset, dy, dx, bounded


def tiles(delta, valid):
    """A tile needs consistent median sign/magnitude in its four disjoint 8x8 quadrants."""
    half = TILE // 2
    n = SIDE // TILE
    shape = (n, 2, half, n, 2, half)
    keep = valid.reshape(shape).transpose(0, 3, 1, 4, 2, 5).reshape(n, n, 4, half**2)
    values = delta.reshape(shape).transpose(0, 3, 1, 4, 2, 5).reshape(keep.shape)
    supported = (keep.sum(axis=-1) >= 48).all(axis=-1)
    quadrants = np.where(keep[supported], values[supported], np.nan)
    med = np.nanmedian(quadrants, axis=-1)
    signed = np.zeros(supported.shape, dtype=np.int8)
    brighter = (med >= TILE_CHANGE).all(axis=-1)
    darker = (med <= -TILE_CHANGE).all(axis=-1)
    signed[supported] = brighter.astype(np.int8) - darker
    return signed, int(supported.sum())


def largest_patch(signed):
    def max_size(mask):
        labels, _ = ndimage.label(mask, structure=ADJACENCY)
        return int(np.bincount(labels.ravel())[1:].max(initial=0))

    return max(max_size(signed > 0), max_size(signed < 0))


def diagnose(current, previous):
    """Probe change, then abstain whenever support or the bounded fit fails."""
    if any(rgb.shape != (SIDE, SIDE, 3) or rgb.dtype != np.uint8 for rgb in (current, previous)):
        raise ValueError("Expected native 480-square uint8 RGB")
    blank = np.zeros((SIDE // TILE, SIDE // TILE), dtype=np.int8)
    status = dict(decision="identical_crop", raw_q95_dn=0., corrected_q95_dn=None, fit=None,
                  supported_tiles=0, changed_tiles=0, largest_patch=0)
    if np.array_equal(current, previous):
        return status, blank
    a, b = luma(current), luma(previous)
    valid = APERTURE & (a > MIN_LEVEL) & (a < MAX_LEVEL) & (b > MIN_LEVEL) & (b < MAX_LEVEL)
    status.update(decision="unresolved_fit", raw_q95_dn=None)
    if int(valid.sum()) < 4096:
        return status, blank
    raw = (a - b)[valid]
    status["raw_q95_dn"] = float(np.quantile(np.abs(raw - np.median(raw)), .95))
    fit = shift_fit(a, b)
    if fit is None:
        return status, blank
    gain, offset, dy, dx, bounded = fit
    status["fit"] = dict(gain=gain, offset_dn=offset, dy_px=dy, dx_px=dx, at_bound=bounded)
    shifted = ndimage.shift(b, (dy, dx), order=1, mode="nearest", prefilter=False)
    valid = APERTURE & (a > MIN_LEVEL) & (a < MAX_LEVEL) & (shifted > MIN_LEVEL) & (shifted < MAX_LEVEL)
    # Compare only where one affine response does not predict clipping.
    expected = gain * shifted + offset
    valid &= (expected > MIN_LEVEL) & (expected < MAX_LEVEL)
    if int(valid.sum()) < 4096:
        return status, blank
    delta = a - expected
    signed, support = tiles(delta, valid)
    patch = largest_patch(signed)
    if bounded or support < 6 * PATCH:
        decision = "unresolved_fit"
    else:
        decision = "coherent" if patch >= PATCH else "no_coherent_change"
    status.update(decision=decision, corrected_q95_dn=float(np.quantile(np.abs(delta[valid]), .95)),
                  supported_tiles=support, changed_tiles=int(np.count_nonzero(signed)), largest_patch=patch)
    return status, signed


def quantize(rgb):
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def encode(rgb, fmt, **options):
    buf = BytesIO()
    Image.fromarray(rgb).save(buf, fmt, **options)
    with Image.open(buf) as f:
        return np.array(f.convert("RGB"))


def controls(rgb, rng):
    """Known unchanged sources and synthetic moving brightness veils, in native pixels."""
    yield "exact", rgb, rgb
    other = encode(rgb, "PNG", compress_level=0)
    yield "png", other, rgb
    jpeg55 = encode(rgb, "JPEG", quality=55)
    yield "jpeg55", jpeg55, rgb
    yield "jpeg85", encode(rgb, "JPEG", quality=85), rgb
    noise = rng.normal(size=rgb.shape).astype(np.float32)
    for sigma in (3, 8):
        yield f"noise{sigma}", quantize(rgb + sigma * noise), rgb
    yield "gain_offset", quantize(1.15 * rgb + 6), rgb
    shift = (1.25, -1.75, 0)
    yield "shift", ndimage.shift(rgb, shift, order=1, mode="nearest", prefilter=False), rgb
    moved = ndimage.shift(jpeg55, shift, order=1, mode="nearest", prefilter=False)
    yield "combined", quantize(1.15 * moved + 6 + 3 * noise), rgb
    # A spatial response change is an intentionally ambiguous negative.
    local = 1 + .14 * np.exp(-((X - 293)**2 + (Y - 205)**2) / (2 * 45**2))
    yield "local_gain", quantize(rgb * local[..., None]), rgb
    yield "defocus", quantize(ndimage.gaussian_filter(rgb.astype(np.float32), (2.5, 2.5, 0))), rgb
    x0, y0 = rng.integers(175, 255, size=2)
    before = np.exp(-(((X - x0) / 37)**2 + ((Y - y0) / 26)**2) / 2)[..., None]
    after = np.exp(-(((X - x0 - 32) / 37)**2 + ((Y - y0 - 23) / 26)**2) / 2)[..., None]
    for amp in (2, 6, 12):
        yield f"veil{amp}", quantize(rgb + amp * after), quantize(rgb + amp * before)
    yield "veil6_noise3", quantize(rgb + 6 * after + 3 * noise), quantize(rgb + 6 * before)


def summarize(rows):
    def median(field):
        values = [r[field] for r in rows if r[field] is not None]
        return float(np.median(values)) if values else None

    return dict(pairs=len(rows), first_screen=dict(Counter(r["first_screen"] for r in rows)),
                decisions=dict(Counter(r["decision"] for r in rows)),
                coherent_first_screen_vetoes=sum(r["decision"] == "coherent"
                                                and r["first_screen"] != "pass" for r in rows),
                native_q95_dn_median=median("raw_q95_dn"), corrected_q95_dn_median=median("corrected_q95_dn"),
                median_largest_patch_tiles=median("largest_patch"))


def by_camera(rows):
    buckets = defaultdict(list)
    for row in rows:
        buckets[row["camera"]].append(row)
    return dict(all=summarize(rows), cameras={camera: summarize(v) for camera, v in buckets.items()})


def run(pilot, reference, out):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    records = json.loads(trex.checked(pilot / "manifest.json", trex.PILOT))
    lookup = {row["id"]: row for row in records}
    schedule = replay.schedule(records)
    evidence = json.loads(reference.read_text())
    if (evidence["manifest"] != trex.PILOT or evidence["code"] != sha256_file(replay.__file__)
            or evidence["common"] != sha256_file(external.__file__)):
        raise ValueError("Unexpected reference replay")
    references = {key: {row["id"]: row for row in rows} for key, rows in evidence["rows"].items()}
    if len(lookup) != 240 or [sum(v is not None for v in s.values()) for s in schedule.values()] != [231, 60]:
        raise ValueError("Incomplete pilot roster")

    @lru_cache(maxsize=24)
    def frame(name):
        rgb = native_frame(pilot, lookup[name])
        return rgb, model_grid(rgb)

    real, synthetic = {}, defaultdict(list)
    triples = defaultdict(list)
    for label, pairs in schedule.items():
        results = []
        previous_fields = {}
        for name, prior in pairs.items():
            if prior is None:
                continue
            ref = references[label][name]
            row = lookup[name]
            if ref["previous_id"] != prior or ref["camera"] != row["camera"]:
                raise ValueError("Reference and verified pilot disagree")
            current, small = frame(name)
            past, small_past = frame(prior)
            diagnostic, field = diagnose(current, past)
            first = integrity.screen(small, small_past) or "pass"
            if first != "pass" and first != ref["content"]:
                raise ValueError("First screen disagrees with held reference")
            results.append(dict(id=name, previous_id=prior, camera=row["camera"], age_s=ref["age"],
                                first_screen=first, reference_decision=ref["content"],
                                native_identical=row["rgb_sha256"] == lookup[prior]["rgb_sha256"],
                                **diagnostic))
            if label == "immediate":
                coherent = diagnostic["decision"] == "coherent"
                earlier = previous_fields.pop(prior, None)
                if earlier is not None:
                    prior_coherent, prior_field = earlier
                    overlap = np.where(field == prior_field, field, 0)
                    triples[row["camera"]].append((coherent and prior_coherent, largest_patch(overlap)))
                previous_fields[name] = coherent, field
        real[label] = results

    rng = np.random.default_rng(124)
    for row in records:
        name = row["id"]
        if trex.nominal_slot(trex.utc(row["utc"])) not in ANCHOR_SLOTS:
            continue
        source, small = frame(name)
        for kind, current, past in controls(source, rng):
            diagnostic, _ = diagnose(current, past)
            first = integrity.screen(small if current is source else model_grid(current),
                                     small if past is source else model_grid(past)) or "pass"
            synthetic[kind].append(dict(id=name, camera=row["camera"], first_screen=first, **diagnostic))
    if set(synthetic) != NEGATIVES | POSITIVES or any(len(rows) != 48 for rows in synthetic.values()):
        raise ValueError("Incomplete matched control sample")

    def continuity(v):
        return dict(triples=len(v), both_coherent=sum(both for both, _ in v),
                    both_with_shared_patch=sum(both and patch >= PATCH for both, patch in v))

    write_json(out, dict(
        research_only=True, runtime_eligible=False, final_test_used=False, manifest=trex.PILOT,
        reference=sha256_file(reference), code=sha256_file(__file__),
        parameters=dict(center_radius_native_px=RADIUS, tile_side_native_px=TILE, tile_change_dn=TILE_CHANGE,
                        connected_tiles=PATCH, gain_bounds=GAIN_RANGE, offset_bound_dn=OFFSET_LIMIT,
                        shift_bound_native_px=SHIFT_LIMIT, control_anchor_slots=ANCHOR_SLOTS, seed=124),
        real_summary={label: by_camera(rows) for label, rows in real.items()},
        three_exposure_continuity=dict(all=continuity([item for v in triples.values() for item in v]),
                                       cameras={k: continuity(v) for k, v in triples.items()}),
        controls_summary={k: dict(veil_injected=k in POSITIVES, **by_camera(rows))
                          for k, rows in synthetic.items()},
        limitation="Coherent luma is an image change. Auroral, instrumental and local response changes can pass. "
                   "Control and real pairs reuse exposures from three site-nights. Consecutive pairs share "
                   "the middle exposure, so agreement of their residuals is descriptive.",
        rows=real, controls=dict(synthetic),
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pilot", "reference", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
