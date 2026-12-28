"""Synthetic two-exposure test of detector motion and pupil impostors."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from . import companion_dither as method
from . import companion_study as layouts
from . import companions
from . import empirical_pupils as peer
from . import empirical_study as scoring
from . import profile_sweeps as io
from . import python_methods as pm
from . import scenarios as sc
from . import sparse_study as science

SEEDS = (1726475301, 1726475302)
KINDS = (
    "undithered_shell", "fixed_shell", "moving_shell", "fixed_faint", "wrong_dither",
    "pointing_error", "masked", "crowded",
)


def _vector(index):
    return np.array((4.8, -3.2) if index % 2 == 0 else (-3.3, 4.7))


def exposures(seed, index, radius, ratio, distance, kind):
    """Render exactly two independent science exposures for a known station offset."""
    first = next(layouts.images(seed, index, radius, ratio, distance, varied=True))
    if kind == "crowded":
        first = scoring._control(first, "crowded")
    supplied = _vector(index) if kind not in ("undithered_star", "undithered_shell") else np.zeros(2)
    actual = supplied.copy()
    if kind == "wrong_dither":
        supplied += [2.75, -1.85]
    if kind == "pointing_error":
        actual += [0.55, -0.42]
    field_fixed = kind in ("undithered_shell", "fixed_shell")
    stars = []
    for i, p in enumerate(first.sources):
        change = np.zeros(2) if field_fixed or (kind == "fixed_faint" and i % 2) else actual
        pupil = dict(p.psf, r_out_px=p.psf["r_out_px"] + 4.0)
        stars.append((p.x + change[0], p.y + change[1], p.flux, pupil))
    second = sc._v2_frame(
        f"dev_dither_{seed}_{index}",
        "Second pupil exposure with specified detector translation",
        seed, index * 5 + 2, sc.SPLIT_DEV, "dev_companion_dither",
        stars, {}, first.width, first.height, sky=first.background,
        sigma_adu=float(np.median(first.noise_std)),
    )
    if kind in ("undithered_shell", "fixed_shell", "moving_shell"):
        return (replace(first, sources=[]), replace(second, sources=[])), method.Dither(*supplied), actual
    if kind == "fixed_faint":
        return (replace(first, sources=first.sources[::2]), replace(second, sources=second.sources[::2])), method.Dither(*supplied), actual
    if kind == "masked":
        bad = np.zeros(second.image.shape, dtype=bool)
        for star in second.sources[1::4]:
            x, y = round(star.x), round(star.y)
            bad[y - 2:y + 3, x - 2:x + 3] = True
        second = replace(second, masks=dict(second.masks, bad_pixel=bad))
    return (first, second), method.Dither(*supplied), actual


def trial(specification):
    frames, known, actual = exposures(**specification)
    started = perf_counter()
    stations = tuple(
        peer.measure(companions.Exposure.measure(frame.image, pm.variant_unusable_mask(frame.image, frame.masks)))
        for frame in frames
    )
    detection_sec = perf_counter() - started
    tick = perf_counter()
    decision = method.verify(*stations, known)
    verification_sec = perf_counter() - tick
    secondaries = set(range(1, 12, 2)) if len(frames[0].sources) >= 12 else set()
    anchors = [[a[i] for a in decision.matches] for i in (0, 1)]
    matched = [scoring._truth_matches(rows, f) for rows, f in zip(anchors, frames, strict=True)]
    verified_anchors = sum(i in matched[0] and matched[0][i] == matched[1].get(i) for i in range(len(decision.matches)))
    proposals = [tuple(item.candidate for item in pair) for pair in decision.measurements]
    rows = tuple([asdict(pair[i]) for pair in proposals] for i in (0, 1))
    recovery = scoring._quality(rows, frames, secondaries, proposals)
    targets = science._science_targets(frames, secondaries)
    images = science._science_image(targets, decision.measurements)
    return dict(
        **specification, inputs=[f.input_hashes() for f in frames], exposures=2,
        true_companions=len(secondaries), target_anchors=len(frames[0].sources) - len(secondaries),
        supplied=asdict(known), actual=actual.tolist(),
        eligible_anchor_links=len(decision.matches), verified_anchor_links=verified_anchors,
        wrong_anchor_links=len(decision.matches) - verified_anchors,
        reasons=decision.reasons, recovery=recovery, images=images,
        detection_sec=detection_sec, verification_sec=verification_sec,
    )


def plans():
    for seed in SEEDS:
        for i, (radius, ratio) in enumerate(product((18, 26, 34), (0.06, 0.12))):
            for kind in ("undithered_star", "dithered_star"):
                yield dict(seed=seed, index=100 + i, radius=radius, ratio=ratio, distance=0.65, kind=kind)
        paired = {
            "undithered_shell": 0, "fixed_shell": 0, "moving_shell": 0,
            "fixed_faint": 1, "wrong_dither": 2, "pointing_error": 2, "masked": 3, "crowded": 4,
        }
        for i, radius in enumerate((18, 34)):
            for kind in KINDS:
                yield dict(seed=seed, index=200 + i * 10 + paired[kind],
                           radius=radius, ratio=0.12, distance=0.65, kind=kind)


def summary(rows):
    reasons = Counter()
    for r in rows:
        reasons.update(r["reasons"])
    stages = [v for row in rows for v in row["images"]]
    apertures = [a for v in stages for a in v["primary_apertures"]]
    expected = sum(v["before"] for v in stages)
    remaining = sum(v["after"] for v in stages)
    proposals = [p for r in rows for p in r["recovery"]["added"]]
    return dict(
        fields=len(rows), exposures=sum(r["exposures"] for r in rows),
        true_companions=sum(r["true_companions"] for r in rows),
        eligible_anchor_links=sum(r["eligible_anchor_links"] for r in rows),
        verified_anchor_links=sum(r["verified_anchor_links"] for r in rows),
        wrong_anchor_links=sum(r["wrong_anchor_links"] for r in rows),
        confirmed_proposals=sum(p["confirmed"] for p in proposals),
        unconfirmed_proposals=sum(not p["confirmed"] for p in proposals),
        both=sum(r["recovery"]["both"] for r in rows),
        first=sum(r["recovery"]["first"] for r in rows),
        second=sum(r["recovery"]["second"] for r in rows),
        primary_aperture_bias=[float(np.mean([a[i] for a in apertures])) for i in (0, 1)] if apertures else None,
        remaining_fraction=remaining / expected if expected else None,
        subtraction_error=remaining,
        median_detection_sec=float(np.median([r["detection_sec"] for r in rows])),
        median_verification_sec=float(np.median([r["verification_sec"] for r in rows])),
        reasons=dict(reasons),
    )


def run(output, seed=None):
    output.mkdir(parents=True, exist_ok=False)
    specs = [p for p in plans() if seed is None or p["seed"] == seed]
    sources = layouts._sources()
    io.dump(output / "protocol.json", dict(
        dev_only=True, runtime_eligible=False, exposures_per_layout=2,
        plans=len(specs), seeds=sorted({p["seed"] for p in specs}), sources=sources,
    ))
    groups = {}
    with (output / "cases.jsonl").open("x") as stream:
        for spec in specs:
            row = trial(spec)
            groups.setdefault(f'{row["kind"]}:ratio={row["ratio"]}', []).append(row)
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=stream, flush=True)
    if layouts._sources() != sources:
        raise ValueError("Source changed during the dither study")
    io.dump(output / "summary.json", {k: summary(v) for k, v in groups.items()})
    io.dump(output / "hashes.json", {k: io.sha(output / k) for k in ("cases.jsonl", "protocol.json", "summary.json")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--seed", type=int, choices=SEEDS)
    run(**vars(cli.parse_args()))
