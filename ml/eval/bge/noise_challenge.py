"""Separate low-noise extraction errors on stars, diffuse knots and blanks.

This development-only study compares the old RMS with a residual estimate,
with and without the stellar shape veto. Truth is used only for scoring.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from . import metrics, profile_sweeps, python_methods, scenarios as sc, sky_support, smooth_sky, smooth_study


DESIGN = (1726436513, 1726436533, 1726436551, 1726436567, 1726436573, 1726436591)
REPLICATION = (1726436807, 1726436819, 1726436837, 1726436851, 1726436871, 1726436893)
PSFS = {"blank": None, "gaussian": sc.GAUSS_PSF, "moffat": sc.MOFFAT_PSF,
        "sharp": dict(model="gaussian", sigma_px=1.35), "soft": dict(model="gaussian", sigma_px=3.2),
        "pupil": dict(model="annulus", r_in_px=2.6, r_out_px=6., sigma_seeing_px=1.6)}
# The last control has the same width and shape as a nominal Gaussian
# star. A single exposure cannot resolve that ambiguity from shape alone.
PATCHES = {"diffuse": (12., 9.), "short": (6., 3.75), "narrow": (3.8, 2.5), "same": (2., 2.)}
SKIES = ("clean", *PATCHES, "ridges")
ARMS = ("fixed", "proposed", "guard")


def cases(seed):
    """Hold source locations, noise and illumination draws fixed across the paired arms."""
    field = sc.curved_bowl(seed=seed)
    h, w = field.image.shape
    y, x = np.indices((h, w))
    rng = np.random.default_rng([seed, 1408])
    g = rng.normal(size=(h, w)).astype(np.float32)
    backgrounds = {name: field.background.copy() for name in SKIES}
    for _ in range(5):
        u, v = rng.uniform(.12, .88, 2)
        dx, dy = x-w*u, y-h*v
        theta = rng.uniform(-np.pi, np.pi)
        a = dx*np.cos(theta)+dy*np.sin(theta)
        b = dy*np.cos(theta)-dx*np.sin(theta)
        peak = rng.uniform(60., 120.)
        for k, (major, minor) in PATCHES.items():
            backgrounds[k] += peak*np.exp(-.5*((a/major)**2+(b/minor)**2))
    backgrounds["ridges"] += 70*np.exp(-.5*((x-.35*w-.39*y)/6.5)**2)
    backgrounds["ridges"] += 70*np.exp(-.5*((y-.61*h+.25*x)/4.)**2)
    for profile, psf in PSFS.items():
        if psf is None:
            signal, sources = np.zeros_like(field.source_image), []
        else:
            signal, sources = sc.add_stars(field.image.shape, [(q.x, q.y, q.flux, psf) for q in field.sources])
            sc.assign_blend_groups(sources, 10.)
        for condition, noise in (("flat", np.full_like(g, 10.)), ("ramp", np.asarray(8.+5.*(y+.5)/h, np.float32))):
            for key, bg in backgrounds.items():
                name = f"{profile}-{condition}-{key}"
                image = np.asarray(bg+noise*g+signal, np.float32)
                meta = dict(field.metadata, scenario="residual_noise", split="dev",
                            params=dict(psf=psf, noise=condition, sky=key, stars=len(sources)))
                frame = replace(field, id=name, description=name, image=image, background=bg,
                                sources=sources, source_image=signal, noise_std_sky=noise, noise_std=noise,
                                metadata=meta)
                yield profile, condition, key, frame


def score(frame, measurement):
    if measurement["detection"]["status"] != "completed":
        raise ValueError("Missing detection in residual-noise challenge")
    truth = [s.to_json() for s in frame.sources]
    raw = metrics.detection_metrics(measurement["candidates"], truth, frame.width, frame.height,
                                    frame.source_image, frame.noise_std_sky)
    accepted = measurement["accepted"]
    unmatched = metrics.hfr_metrics(accepted, truth)["n_unmatched_accepted"]
    return dict(stars=len(truth), matched=raw["n_matched"], false=raw["false_detections"],
                fragments=raw["fragments_on_sources"], focus_matched=len(accepted)-unmatched,
                focus_unmatched=unmatched)


def trial(frame):
    if frame.metadata.get("split") != "dev" or frame.metadata["scenario"] != "residual_noise":
        raise ValueError("Expected generated development images")
    _, fixed, proposed, selected, info = smooth_study.detection_trial(frame, 64, refit_noise=True)
    observations = (fixed, proposed, selected)
    results = {name: score(frame, obs["measurement"])
               for name, obs in zip(ARMS, observations, strict=True)}
    return dict(seed=frame.metadata["seed"], inputs=frame.input_hashes(), info=info, arms=results)


def summary(rows):
    def collect(subset):
        data = dict(frames=len(subset), decisions=Counter(r["info"]["noise_fit"] for r in subset))
        for arm in ARMS:
            totals = Counter()
            for row in subset:
                totals.update(row["arms"][arm])
            data[arm] = totals
        return data

    return dict(blank=collect([r for r in rows if r["profile"] == "blank"]),
                stellar={s: collect([r for r in rows if r["profile"] != "blank" and r["sky"] == s])
                         for s in SKIES},
                clean_by_profile={p: collect([r for r in rows if r["sky"] == "clean" and r["profile"] == p])
                                  for p in PSFS if p != "blank"})


def run(out, *, replication=False):
    seeds = REPLICATION if replication else DESIGN
    out.mkdir(parents=True, exist_ok=False)
    modules = (smooth_study, smooth_sky, sky_support, metrics, sc, python_methods)
    paths = [Path(__file__), *(Path(m.__file__) for m in modules)]

    def hashes():
        return {p.name: profile_sweeps.sha(p) for p in paths}

    receipt = dict(sources=hashes(), seeds=seeds, dev_only=True, runtime_eligible=False,
                   replication=replication, profiles=PSFS, patches=PATCHES)
    profile_sweeps.dump(out/"protocol.json", receipt)
    rows = []
    with (out/"rows.jsonl").open("x") as stream:
        for seed in seeds:
            for profile, condition, sky, frame in cases(seed):
                record = dict(profile=profile, condition=condition, sky=sky, **trial(frame))
                rows.append(record)
                print(json.dumps(record, allow_nan=False), file=stream, flush=True)
    if hashes() != receipt["sources"] or len(rows) != len(seeds)*len(PSFS)*len(SKIES)*2:
        raise ValueError("Incomplete or inconsistent challenge")
    results = summary(rows)
    profile_sweeps.dump(out/"summary.json", dict(results, protocol=profile_sweeps.sha(out/"protocol.json"),
                                                  rows=profile_sweeps.sha(out/"rows.jsonl")))
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--replication", action="store_true")
    args = cli.parse_args()
    print(json.dumps(run(args.out, replication=args.replication), allow_nan=False, indent=2))
