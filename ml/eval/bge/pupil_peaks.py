"""Inspect compact residuals on already resolved hollow pupils.

These are diagnostics for conflicting profiles. A peak could be a knot,
defect or other contaminant and cannot simply be another focus sample.
"""

from __future__ import annotations

import json
from argparse import ArgumentParser
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
from scipy import ndimage

from . import integrated_profile, metrics, pupil_search, python_methods, smooth_study
from . import profile_sweeps as io
from . import scenarios as sc


def inspect_peak(image, bad, p):
    """Inspect one candidate with a fully usable reference and fitting window."""
    x, y, r = p["x"], p["y"], p["r"]
    if not np.isfinite([x, y, r]).all() or not 15 <= r <= 52:
        raise ValueError("Invalid rim geometry")
    h = int(np.ceil(1.5 * r + 12))
    a, b = round(x), round(y)
    if min(a, b, image.shape[1] - 1 - a, image.shape[0] - 1 - b) < h:
        return
    cut = np.s_[b - h : b + h + 1, a - h : a + h + 1]
    if bad[cut].any():
        return
    data = image[cut].astype(float)
    if not np.isfinite(data).all():
        return
    yy, xx = np.mgrid[cut]
    u, v = xx - x, yy - y
    radius = np.hypot(u, v)
    noise = np.median(np.abs(np.diff(np.diff(data, axis=0), axis=1))) / 1.34898
    if noise <= 0:
        return
    back = (radius > 1.25 * r) & (radius < 1.75 * r)
    design = np.stack([np.ones_like(u), u, v], axis=-1)
    for _ in range(2):
        if back.sum() < 50:
            return
        coeff = np.linalg.lstsq(design[back], data[back], rcond=None)[0]
        signal = data - design @ coeff
        back &= abs(signal) < 4 * noise
    grid = np.arange(0.25, 1.35 * r, 0.25)
    angle = np.arange(144) * np.pi / 72
    sample = ndimage.map_coordinates(
        signal,
        [grid[:, None] * np.sin(angle) + y - b + h, grid[:, None] * np.cos(angle) + x - a + h],
        order=1,
        prefilter=False,
    )
    med = np.median(sample, axis=1)
    scatter = np.median(abs(sample - med[:, None]), axis=1) / 0.67449
    # Use the background plane in the small central hole, where
    # a compact peak could influence most angular samples.
    med[grid < 0.12 * r] = 0.0
    res = signal - np.interp(radius, grid, med, right=0.0)
    scale = np.maximum(noise, np.interp(radius, grid, scatter, right=noise))
    smooth = ndimage.gaussian_filter(res / scale, 1.0)
    smooth[radius > 1.45 * r] = -np.inf
    j, i = np.unravel_index(np.argmax(smooth), smooth.shape)
    if smooth[j, i] < 7:
        return
    patch = np.s_[j - 10 : j + 11, i - 10 : i + 11]
    # Estimate scatter of the nonsymmetric parts from other directions.
    # Omit the proposed core and allow for interpolation of pixel noise.
    dx = grid[:, None] * np.cos(angle) + x - a + h - i
    dy = grid[:, None] * np.sin(angle) + y - b + h - j
    other = np.hypot(dx, dy) > 6.0
    dev = np.clip(sample - med[:, None], -6 * noise, 6 * noise)
    var = (other * dev**2).sum(1) / np.maximum(1, other.sum(1))
    extra = np.maximum(0.0, ndimage.gaussian_filter1d(var, 3) - 0.45 * noise**2)
    sigma = np.sqrt(noise**2 + np.interp(radius[patch], grid, extra, right=0.0))
    fit = integrated_profile.fit_profile(res[patch], np.zeros_like(sigma), sigma, sampled=True, fit_plane=True)
    if (
        fit["reason"] is not None
        or fit["fitted_snr"] < 25
        or fit["axis_ratio"] < 0.7
        or not 1.0 <= fit["hfr_px"] <= 3.0
        or fit["sampled_hfr_px"] is None
        or not 0 < fit["sampled_hfr_px"] <= 3.0
    ):
        return
    dx, dy = fit["center_xy"]
    if np.hypot(dx - 10, dy - 10) > 1.5:
        return
    return dict(
        x=float(xx[j, i] + dx - 10),
        y=float(yy[j, i] + dy - 10),
        hfr_px=fit["sampled_hfr_px"],
        snr=fit["fitted_snr"],
        chi=fit["reduced_chi2"],
    )


def candidates(image, bad):
    radial, _ = pupil_search.detect(image, bad)
    peaks = []
    for p in radial:
        if any(
            q is not p and np.hypot(p["x"] - q["x"], p["y"] - q["y"]) < 1.8 * p["r"] + q["r"] for q in radial
        ):
            continue
        q = inspect_peak(image, bad, p)
        if q is not None:
            peaks.append(dict(q, rim=[p["x"], p["y"], p["r"]]))
    return peaks


RATIOS = (0.012, 0.045, 0.16)
OFFSETS = (0.08, 0.25, 0.77, 0.98, 1.15, 1.37)
SITES = ((86, 72), (224, 72), (362, 72), (86, 200), (224, 200), (362, 200), (224, 328))


def render(seed, offset, ratio, kind):
    if kind not in ("mixed", "pupils", "impulses", "knots"):
        raise ValueError("Unknown residual test")
    rng = np.random.default_rng([seed, 863])
    r = rng.uniform(20, 30)
    optical = sc._pupil_psf(
        r,
        rng.uniform(0.25, 0.42),
        rng.uniform(1.0, 1.7),
        rng.choice([3, 4]),
        rng.uniform(0.007, 0.018),
        rng.uniform(0, np.pi / 2),
    )
    stars = []
    points = []
    for i, (a, b) in enumerate(SITES):
        x, y = np.array([a, b]) + rng.uniform(-0.7, 0.7, 2)
        flux = rng.uniform(360000, 480000)
        stars.append((x, y, flux, optical))
        if i in (0, 3, 6):
            angle = rng.uniform(0, 2 * np.pi)
            psf = dict(model="moffat", fwhm_px=rng.uniform(2.5, 3.5), beta=rng.uniform(2.4, 4.2))
            points.append((x + offset * r * np.cos(angle), y + offset * r * np.sin(angle), ratio * flux, psf))
    y, x = np.indices((400, 448))
    dx, dy = rng.uniform(-0.25, 0.25, 2)
    sky = (1000 + (x - 224) * dx + (y - 200) * dy).astype(np.float32)
    if kind == "impulses":
        for x, y, flux, _ in points:
            sky[round(y), round(x)] += min(0.1 * flux, 5000)
    if kind in ("mixed", "knots"):
        stars.extend(points)
    frame = sc._v2_frame(
        f"dev_peak_{seed}_{offset}_{ratio}_{kind}",
        "Conflicting stellar scales",
        seed,
        0,
        sc.SPLIT_DEV,
        "dev_mixed_scales",
        stars,
        dict(radius=r),
        448,
        400,
        sky=sky,
        sigma_adu=rng.uniform(8, 14),
    )
    if kind == "knots":
        # Same bytes as 'mixed', now deliberately interpreted as diffuse
        # emission on this development control.
        knots, _ = sc.add_stars(sky.shape, points)
        frame = replace(
            frame,
            sources=frame.sources[: len(SITES)],
            source_image=frame.source_image - knots,
            background=frame.background + knots,
        )
    return frame


def score(peaks, truth):
    matches = metrics.match_greedy(
        [(q["x"], q["y"]) for q in peaks], [(s.x, s.y) for s in truth], [1.5] * len(truth)
    )
    err = [abs(peaks[i]["hfr_px"] / truth[j].hfr_true_px - 1) for i, j, _ in matches]
    return dict(
        total=len(peaks),
        matches=len(matches),
        unmatched=len(peaks) - len(matches),
        within10=sum(e <= 0.10 for e in err),
        over20=sum(e > 0.20 for e in err),
    )


def trial(seed, offset, ratio, kind):
    frame = render(seed, offset, ratio, kind)
    mask = python_methods.variant_unusable_mask(frame.image, frame.masks)
    peaks = candidates(frame.image, mask)
    truth = frame.sources[len(SITES) :]
    _, _, _, baseline, _ = smooth_study.detection_trial(frame, 64, refit_noise=True)
    # Count compact accepted widths separately from broad pupils.
    measured = [p for p in baseline["measurement"]["accepted"] or [] if p["hfr_px"] <= 3.0]
    return dict(
        seed=seed,
        offset=offset,
        ratio=ratio,
        kind=kind,
        truth=len(truth),
        inputs=frame.input_hashes(),
        existing=score(measured, truth),
        diagnostic=score(peaks, truth),
        peaks=peaks,
    )


def totals(rows):
    result = dict(fields=len(rows), truth=sum(q["truth"] for q in rows))
    for arm in ("existing", "diagnostic"):
        result[arm] = {k: sum(row[arm][k] for row in rows) for k in rows[0][arm]}
    return result


def run(out, replicate=False):
    start = 1726463801 if replicate else 1726462801
    seeds = list(range(start, start + 6))
    out.mkdir(exist_ok=False, parents=True)
    modules = (
        integrated_profile,
        pupil_search,
        smooth_study,
        python_methods,
        sc,
        metrics,
        io,
        smooth_study.sky_support,
    )

    def code():
        return {p.name: io.sha(p) for p in [Path(__file__), *(Path(m.__file__) for m in modules)]}

    plan = dict(
        dev_only=True, runtime_eligible=False, seeds=seeds, offsets=OFFSETS, ratios=RATIOS, sources=code()
    )
    io.dump(out / "protocol.json", plan)
    rows = []
    with (out / "peaks.jsonl").open("x") as stream:
        for seed in seeds:
            grouped = [trial(seed, d, q, "mixed") for d, q in product(OFFSETS, RATIOS)]
            grouped.extend(trial(seed, 0.77, 0.045, k) for k in ("pupils", "impulses", "knots"))
            ref = next(r for r in grouped if r["offset"] == 0.77 and r["ratio"] == 0.045)
            if grouped[-1]["inputs"] != ref["inputs"] or grouped[-1]["peaks"] != ref["peaks"]:
                raise ValueError("Signal or decision changed under relabeling")
            for row in grouped:
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            rows.extend(grouped)
    if plan["sources"] != code():
        raise ValueError("Code changed")
    mixed = [r for r in rows if r["kind"] == "mixed"]
    summary = {
        k: totals([r for r in rows if r["kind"] == k]) for k in ("mixed", "pupils", "impulses", "knots")
    }
    for name, items in (("offset", OFFSETS), ("ratio", RATIOS)):
        summary[name] = {str(v): totals([r for r in mixed if r[name] == v]) for v in items}
    io.dump(
        out / "summary.json",
        dict(results=summary, protocol=io.sha(out / "protocol.json"), records=io.sha(out / "peaks.jsonl")),
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--replicate", action="store_true")
    run(**vars(cli.parse_args()))
