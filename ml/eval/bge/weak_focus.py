"""Paired weak-field test of fixed versus free exposure photometry.

Only the brightness assumption changes. Both branches use the same
persistent tracks, subpixel pointing model and two-sided curve fitter.
No fitted results, field labels or hidden simulation variables select
an exposure, a track or a flux model.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from . import coarse_sweeps as scenes
from . import profile_sweeps as io
from . import recovery_sweeps as study
from . import recovery_width as width
from . import relative_focus as relative
from . import traditional_focus as classic

COHORTS = {
    "first": range(1726472101, 1726472122),
    "second": range(1726473101, 1726473164),
}
PHASES = (-21, 14, 0, -7, 21, -14, 7)
FIELD = scenes.FAMILIES["moffat_weak"]


def independent_flux(stencil):
    """Profile each non-negative amplitude with no cross-exposure prior.

    For a unit-norm template the gain cancels, leaving the squared positive
    matched score. Retain the common, bounded per-frame translation from
    recovery_width._registered_curves on this new likelihood surface.
    """
    if stencil.ndim != 4 or stencil.shape[2] != 5:
        raise ValueError("Expected frame, star, five pointing offsets, radius")
    center, left, right, down, up = (
        (np.maximum(stencil, 0.0) ** 2).sum(axis=1).transpose(1, 0, 2)
    )
    curve = center.copy()
    for low, high in ((left, right), (down, up)):
        slope = high - low
        curvature = 4 * (2 * center - low - high)
        offset = np.clip(slope / np.maximum(1e-6, curvature), -0.75, 0.75)
        curve += np.maximum(0.0, slope * offset - 0.5 * curvature * offset**2)
    return stencil[:, :, 0, :], curve


def estimates(frames):
    stack = np.stack([f.image for f in frames]).astype(float)
    valid = np.isfinite(stack).all(axis=0)
    for channel, frame in zip(stack, frames, strict=True):
        valid &= channel < frame.metadata["saturation_adu"]
        for mask in frame.masks.values():
            valid &= mask == 0
    stack[:, ~valid] = 0.0
    noise = width._noise(stack, valid)
    tracks = width._tracks(stack, valid, noise, True)[0] if noise > 0.0 else []
    if len(tracks) < 2:
        empty = [dict(star_count=0, hfr=None) for _ in frames]
        return len(tracks), dict(measured=empty, free=empty)
    stencil = np.stack([s[0] for s, _ in tracks], axis=1)
    gain = np.stack([s[1] for s, _ in tracks])
    variants = dict(
        measured=width._registered_curves(stencil, gain), free=independent_flux(stencil)
    )
    return len(tracks), {
        name: [width._measure(a, b) for a, b in zip(scores, curves, strict=True)]
        for name, (scores, curves) in variants.items()
    }


def cases(seeds, setting):
    render_frame = study.renderer(setting)

    @lru_cache(maxsize=126)
    def render(seed, x, i):
        return render_frame(FIELD, seed, "coarse", x, i)

    for index, seed in enumerate(seeds):
        for d in scenes.START_OFFSETS:
            offset = d + PHASES[index % len(PHASES)]
            positions = classic.grid(io.START + offset, 17, 50)
            keys = [(x, i) for x in positions for i in range(scenes.EXPOSURES)]
            frames = [render(seed, x, i) for x, i in keys]
            n, arms = estimates(frames)
            row = dict(
                seed=seed,
                offset=offset,
                setting=setting,
                tracks=n,
                inputs=[f.input_hashes() for f in frames],
            )
            for name, widths in arms.items():
                records = [
                    dict(position=x, hfr=v["hfr"], star_count=v["star_count"])
                    for (x, _), v in zip(keys, widths, strict=True)
                ]
                fit = relative.refit(records, two_sided=True, regularized=True)
                position = fit["best_position"]
                row[name] = dict(
                    error=None
                    if position is None
                    else position - (io.START + FIELD.offset),
                    reason=fit["reason"],
                    measurements=records,
                )
            yield row


def scores(rows):
    out = {}
    for arm in ("measured", "free"):
        errors = [abs(r[arm]["error"]) for r in rows if r[arm]["error"] is not None]
        out[arm] = dict(
            correct=sum(v <= 25 for v in errors),
            tight=sum(v <= 12.5 for v in errors),
            wrong=sum(v > 25 for v in errors),
            declined=len(rows) - len(errors),
        )
    return out


def assess(rows, seeds):
    expected = {
        (s, name, d + PHASES[i % len(PHASES)])
        for i, s in enumerate(seeds)
        for name in study.MIXED
        for d in scenes.START_OFFSETS
    }
    if (
        len(rows) != len(expected)
        or {(r["seed"], r["setting"], r["offset"]) for r in rows} != expected
    ):
        raise ValueError("Incomplete or duplicated weak-star comparison")
    groups = {
        name: scores([r for r in rows if r["setting"] == name]) for name in study.MIXED
    }
    summary = scores(rows)
    ordered = [scores([r for r in rows if r["seed"] == s]) for s in seeds]
    draws = np.random.default_rng(2026).integers(len(seeds), size=(10000, len(seeds)))
    differences = {}
    for metric in summary["free"]:
        delta = np.array([q["free"][metric] - q["measured"][metric] for q in ordered])
        interval = np.quantile(delta[draws].sum(axis=1), [0.025, 0.975])
        differences[metric] = dict(paired=interval.tolist(), by_seed=delta.tolist())
    checks = dict(
        correct_gain=summary["free"]["correct"] > summary["measured"]["correct"],
        positive_lower_bound=differences["correct"]["paired"][0] > 0,
        no_extra_wrong=all(
            g["free"]["wrong"] <= g["measured"]["wrong"] for g in groups.values()
        ),
        tight_preserved=summary["free"]["tight"] >= summary["measured"]["tight"],
    )
    return dict(
        table=dict(groups, all=summary, differences=differences),
        checks=checks,
        passed=all(checks.values()),
    )


def run(output, cohort):
    seeds = COHORTS[cohort]
    paths = [Path(__file__)] + [
        Path(m.__file__)
        for m in (
            study,
            scenes,
            io,
            width,
            relative,
            classic,
            relative.metrics,
            scenes.scenarios,
        )
    ]
    sources = {p.name: io.sha(p) for p in paths}
    output.mkdir(parents=True, exist_ok=False)
    results = []
    raw = output / "weak.jsonl"
    with raw.open("x") as f:
        for setting in study.MIXED:
            for row in cases(seeds, setting):
                print(json.dumps(row, allow_nan=False), file=f)
                results.append(
                    {k: row[k] for k in ("seed", "offset", "setting")}
                    | {
                        arm: dict(error=row[arm]["error"])
                        for arm in ("measured", "free")
                    }
                )
    if any(io.sha(p) != sources[p.name] for p in paths):
        raise ValueError("Changed code during study")
    io.dump(
        output / "summary.json",
        dict(
            dev_only=True,
            runtime_eligible=False,
            cohort=cohort,
            seeds=list(seeds),
            phases=PHASES,
            inputs=io.sha(raw),
            sources=sources,
            **assess(results, seeds),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cohort", choices=COHORTS, required=True)
    run(**vars(parser.parse_args()))
