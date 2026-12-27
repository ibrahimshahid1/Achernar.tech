"""Inspect a compact object in the center of a pupil using neighboring profiles."""

import json
from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import numpy as np
from scipy import ndimage

from . import integrated_profile, pupil_search
from . import pupil_edges as edges
from . import pupil_peaks as peaks


def reference(image, mask, p):
    x, y, r = p["x"], p["y"], p["r"]
    a, b = round(x), round(y)
    h = int(np.ceil(r * 1.4)) + 3
    if min(a, b, image.shape[1] - 1 - a, image.shape[0] - 1 - b) < h:
        return
    cut = np.s_[b - h : b + h + 1, a - h : a + h + 1]
    if mask[cut].any():
        return
    z = image[cut].astype(float)
    yy, xx = np.mgrid[cut]
    u, v = xx - x, yy - y
    dist = np.hypot(u, v) / r
    outside = (dist >= 1.18) & (dist < 1.35)
    design = np.stack([np.ones_like(u), u, v], axis=2)
    coeff = np.linalg.lstsq(design[outside], z[outside], rcond=None)[0]
    signal = z - design @ coeff
    scatter = np.median(abs(signal[outside])) / 0.67449
    crest = np.median(signal[(dist > 0.56) & (dist < 0.82)])
    if scatter <= 0 or crest < 6 * scatter:
        return
    return dict(signal=signal, crest=crest, scatter=scatter, u=u, v=v, ox=x - a + h, oy=y - b + h, r=r)


def isolate(p, refs):
    """Align the local ring to a robust template constructed only from peers."""
    target = p[1]
    if len(refs) < 3:
        return
    x0, y0 = p[0]["x"], p[0]["y"]
    a, b = round(x0), round(y0)
    u, v = target["u"], target["v"]
    h = len(u) // 2
    rivals = []
    for q in refs:
        norm = q["r"] / target["r"]
        g = ndimage.map_coordinates(
            q["signal"], [q["oy"] + v * norm, q["ox"] + u * norm], order=1, prefilter=False
        )
        rivals.append(g * target["crest"] / q["crest"])
    template = np.median(np.array(rivals), axis=0)
    residual = target["signal"] - template
    d = np.hypot(u, v) / target["r"]
    # Account for disagreement between different pupils, keeping the target out of its own template.
    var = np.median(abs(np.stack(rivals) - template), axis=0) / 0.67449
    sigma = np.hypot(1.2 * target["scatter"], var)
    smooth = ndimage.gaussian_filter(residual / sigma, 1.0)
    smooth[d > 0.23] = -np.inf
    j, i = np.unravel_index(np.argmax(smooth), smooth.shape)
    if smooth[j, i] < 7:
        return
    patch = np.s_[j - 10 : j + 11, i - 10 : i + 11]
    fit = integrated_profile.fit_profile(
        residual[patch], np.zeros((21, 21)), sigma[patch], sampled=True, fit_plane=True
    )
    if (
        fit["reason"] is not None
        or fit["fitted_snr"] < 25
        or fit["axis_ratio"] < 0.7
        or not 1 <= fit["hfr_px"] <= 3
        or fit["sampled_hfr_px"] is None
        or not 0 < fit["sampled_hfr_px"] <= 3
    ):
        return
    x, y = fit["center_xy"]
    cx = a + i + x - 10 - h
    cy = b + j + y - 10 - h
    if np.hypot(x - 10, y - 10) > 1.5 or np.hypot(cx - x0, cy - y0) > 0.23 * target["r"]:
        return
    return dict(
        x=float(cx),
        y=float(cy),
        hfr_px=fit["sampled_hfr_px"],
        snr=fit["fitted_snr"],
        chi=fit["reduced_chi2"],
        peers=len(refs),
    )


def recover(image, bad, earlier):
    """Keep earlier pupil_peaks results. Inspect only unclaimed circles."""
    image = np.asarray(image, dtype=np.float32)
    mask = bad | ~np.isfinite(image)
    good, _ = pupil_search.detect(image, mask)
    if len(good) < 3:
        return earlier
    refs = []
    for item in good:
        q = reference(image, mask, item)
        if q is not None:
            refs.append((item, q))
    if len(refs) < 3:
        return earlier
    z = image.copy()
    z[mask] = 0.0
    valid = ~ndimage.maximum_filter(mask, 3)
    dp = valid[1:, 1:]
    if not dp.any():
        return earlier
    noise = np.median(abs(np.diff(np.diff(z, axis=0), axis=1))[dp]) / 1.34898
    if noise <= 0:
        return earlier
    z -= np.median(z[~mask])
    out = list(earlier)
    for arg in edges._votes(np.clip(z, -40 * noise, 60 * noise), mask, noise):
        info = edges._fit(z, mask, noise, *arg)
        if info is None:
            continue
        x, y, r, _ = info
        if any(np.hypot(q["rim"][0] - x, q["rim"][1] - y) < 0.5 * r for q in out):
            continue
        if any(0.15 * r < np.hypot(q["x"] - x, q["y"] - y) < 1.8 * r + q["r"] for q in good):
            continue
        p = dict(x=x, y=y, r=r)
        matches = [
            q
            for item, q in refs
            if 0.95 < q["r"] / r < 1.05 and np.hypot(item["x"] - x, item["y"] - y) > 2.8 * r
        ]
        if len(matches) < 3:
            continue
        region = reference(image, mask, p)
        if region is None:
            continue
        item = isolate((p, region), matches)
        if item is not None:
            out.append(dict(item, rim=[x, y, r]))
    return out


OFFSETS = (0.0, 0.08, 0.17, 0.25, 0.77)


def screen(image, bad, single):
    """Require independent references wherever a bright core could hide the hole."""
    outer = []
    for q in single:
        x, y, r = q["rim"]
        if np.hypot(q["x"] - x, q["y"] - y) > 0.23 * r:
            outer.append(q)
    return recover(image, bad, outer)


def trial(seed, offset, ratio, kind, confirm=False):
    frame = peaks.render(seed, offset, ratio, kind)
    truth = frame.sources[len(peaks.SITES) :]
    mask = peaks.python_methods.variant_unusable_mask(frame.image, frame.masks)
    single = peaks.candidates(frame.image, mask)
    result = recover(frame.image, mask, single)
    if result[: len(single)] != single:
        raise ValueError("Previous peak changed")
    if confirm:
        single, result = result, screen(frame.image, mask, single)
    return dict(
        seed=seed,
        kind=kind,
        offset=offset,
        ratio=ratio,
        truth=len(truth),
        inputs=frame.input_hashes(),
        existing=peaks.score(single, truth),
        diagnostic=peaks.score(result, truth),
        peaks=result,
    )


def run(out, replicate=False, confirm=False):
    start = 1726465801 if replicate else 1726464801
    if confirm:
        start += 2000
    seeds = list(range(start, start + 6))
    out.mkdir(exist_ok=False, parents=True)

    def sources():
        modules = (
            peaks,
            edges,
            integrated_profile,
            peaks.sc,
            peaks.io,
            peaks.python_methods,
            peaks.metrics,
            pupil_search,
        )
        paths = [Path(__file__)] + [Path(m.__file__) for m in modules]
        return {p.name: peaks.io.sha(p) for p in paths}

    plan = dict(
        dev_only=True,
        runtime_eligible=False,
        sources=sources(),
        seeds=seeds,
        offsets=OFFSETS,
        ratios=peaks.RATIOS,
        require_peers_in_core=confirm,
    )
    peaks.io.dump(out / "protocol.json", plan)
    rows = []
    with (out / "peaks.jsonl").open("x") as stream:
        for seed in seeds:
            first = len(rows)
            for d, q in product(OFFSETS, peaks.RATIOS):
                observation = trial(seed, d, q, "mixed", confirm)
                rows.append(observation)
                if d == 0.08 and q == 0.045:
                    for kind in ("pupils", "impulses", "knots"):
                        control = trial(seed, d, q, kind, confirm)
                        if kind == "knots" and (
                            observation["inputs"] != control["inputs"]
                            or observation["peaks"] != control["peaks"]
                        ):
                            raise ValueError("Control changed under relabeling")
                        rows.append(control)
            for row in rows[first:]:
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
    if sources() != plan["sources"]:
        raise ValueError("Code changed during study")
    summary = {
        k: peaks.totals([r for r in rows if r["kind"] == k]) for k in ("mixed", "pupils", "impulses", "knots")
    }
    summary["offset"] = {
        str(v): peaks.totals([r for r in rows if r["kind"] == "mixed" and r["offset"] == v]) for v in OFFSETS
    }
    peaks.io.dump(
        out / "summary.json",
        dict(
            results=summary,
            protocol=peaks.io.sha(out / "protocol.json"),
            records=peaks.io.sha(out / "peaks.jsonl"),
        ),
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--replicate", action="store_true")
    cli.add_argument("--confirm", action="store_true")
    run(**vars(cli.parse_args()))
