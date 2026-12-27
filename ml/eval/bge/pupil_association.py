"""Measure pupil associations independently of detection, HFR error and motor error."""

from __future__ import annotations

import argparse
import json
from itertools import groupby
from pathlib import Path

import numpy as np

from . import aperture_shapes, metrics, profile_sweeps, pupil_search
from . import pupil_recovery as recover
from . import python_methods as pm
from . import scenarios as sc
from . import smooth_study as study


def blends(seed):
    # A close pair of large pupils and a compact peak on a rim stress
    # accidental merging. All members of a pair have their own identities.
    rng = np.random.default_rng([seed, 326])
    centers = [(100 + 155 * i, 100 + 165 * j) for j in range(3) for i in range(4)]
    radius = float(rng.uniform(18, 34))
    pupil = sc._pupil_psf(radius, 0.30, 1.25, 4, 0.011, float(rng.uniform(0.05, 1.4)))
    point = dict(model="moffat", fwhm_px=3.0, beta=3.0)
    angle = rng.uniform(0, 2 * np.pi, len(centers))
    for i, (kind, spacing, model, flux) in enumerate(
        [("pair", 1.6, pupil, 360000), ("rim_peak", 0.76, point, 18000)]
    ):
        stars = []
        for (x, y), a in zip(centers, angle, strict=True):
            stars.append((x, y, 460000, pupil))
            stars.append((x + spacing * radius * np.cos(a), y + spacing * radius * np.sin(a), flux, model))
        yield (
            kind,
            sc._v2_frame(
                "dev_" + kind, "Pupil companions", seed, i, sc.SPLIT_DEV, "dev_companions", stars, {}, 700, 550
            ),
        )


def examples(seed):
    for name, func in [
        ("ridge", sc._ridge_stress_frames),
        ("thin", sc._thin_ridge_frames),
        ("masked", sc._masked_crossing_frames),
    ]:
        for frame in func(seed, "dev_center_" + name):
            yield name if frame.sources else "blank", frame
    for kind, ob, coma in [
        ("pupil", (0.25, 0.35), False),
        ("coma", (0.25, 0.35), True),
        ("filled", None, False),
    ]:
        fields = sc._donut_set(
            "dev_center_" + kind,
            "Centroid checks",
            seed,
            sc.SPLIT_DEV,
            8,
            r_range=(7.0, 40.0),
            obstruction_range=ob,
            vanes=[3, 4] * 4 if kind == "pupil" else None,
            comatic=coma,
        )
        for frame in fields.frames:
            yield kind, frame
    for frame in sc.close_doubles("dev_center_double", seed, sc.SPLIT_DEV).frames:
        yield "compact_doubles", frame
    yield from blends(seed)


def measure(frame):
    if frame.metadata.get("split") != sc.SPLIT_DEV:
        raise ValueError("Use explicitly marked development scenes only")
    _, _, _, result, _ = study.detection_trial(frame, 64, refit_noise=True)
    bad = pm.variant_unusable_mask(frame.image, frame.masks)
    threshold = frame.metadata.get("saturation_adu")
    if threshold is not None:
        bad = bad | (frame.image >= threshold)
    _, _, sampled, _ = study.refine_widths(frame.image, bad, result)
    return recover.compare(frame.image, bad, sampled)


def score(stars, truth):
    """Associate only after all decisions are made, retaining identity for paired scoring."""
    pairs = metrics.match_greedy(
        [(s["x"], s["y"]) for s in stars],
        [(q["x"], q["y"]) for q in truth],
        [metrics.truth_match_radius(q) for q in truth],
    )
    errors = {}
    for i, j, distance in pairs:
        radius = truth[j]["hfr_true_px"]
        if not radius or radius <= 0:
            raise ValueError("Missing development truth radius")
        errors[str(j)] = dict(i=int(i), distance=float(distance), error=abs(stars[i]["hfr_px"] / radius - 1))
    return dict(accepted=len(stars), pairs=errors)


def analyze(frame, group, truth):
    arms, changes = measure(frame)
    widths = [a["hfr_px"] for a in arms["original"]]
    for k, rows in arms.items():
        if k != "refit" and widths != [r["hfr_px"] for r in rows]:
            raise ValueError("Association changed widths")
    return dict(
        name=frame.id,
        group=group,
        inputs=frame.input_hashes(),
        seed=frame.metadata.get("seed"),
        truth=len(truth),
        changes=changes,
        arms={k: score(v, truth) for k, v in arms.items()},
    )


def summary(rows):
    def counts(arm):
        accepted = sum(r["arms"][arm]["accepted"] for r in rows)
        hit = lost = better = worse = clean = degraded = 0
        errors = []
        for r in rows:
            before = r["arms"]["original"]["pairs"]
            after = r["arms"][arm]["pairs"]
            hit += len(after.keys() - before.keys())
            lost += len(before.keys() - after.keys())
            for key in after.keys() & before.keys():
                x, y = before[key]["error"], after[key]["error"]
                better += int(y < x)
                worse += int(y > x)
                clean += int(y <= 0.10 < x)
                degraded += int(x <= 0.1 < y)
            errors.extend(p["error"] for p in after.values())
        return dict(
            accepted=accepted,
            matches=len(errors),
            unmatched=accepted - len(errors),
            gained=hit,
            lost=lost,
            within10=sum(e <= 0.10 for e in errors),
            over20=sum(e > 0.20 for e in errors),
            over50=sum(e > 0.50 for e in errors),
            common_better=better,
            common_worse=worse,
            newly_within10=clean,
            newly_outside10=degraded,
            supported=sum(len(x["arms"][arm]["pairs"]) >= 3 for x in rows),
        )

    return dict(
        frames=len(rows), truth=sum(r["truth"] for r in rows), arms={k: counts(k) for k in rows[0]["arms"]}
    )


def run(out, *, replicate=False):
    out.mkdir(exist_ok=False, parents=True)
    sources = [Path(__file__), Path(study.__file__).with_name("smooth_sky.py")] + [
        Path(m.__file__)
        for m in (
            recover,
            aperture_shapes,
            metrics,
            pm,
            profile_sweeps,
            pupil_search,
            sc,
            study,
            recover.psf,
            study.integrated_profile,
            study.sky_support,
        )
    ]

    def hashes():
        return {p.name: profile_sweeps.sha(p) for p in sources}

    start = 1726442121 if replicate else 1726441121
    seeds = list(range(start, start + 4))
    lock = dict(seeds=seeds, replicate=replicate, sources=hashes(), dev_only=True, runtime_eligible=False)
    profile_sweeps.dump(out / "protocol.json", lock)
    rows = []
    with (out / "rows.jsonl").open("x") as stream:
        for seed in seeds:
            for group, frame in examples(seed):
                record = analyze(frame, group, [q.to_json() for q in frame.sources if q.kind == "star"])
                rows.append(record)
                print(json.dumps(record, allow_nan=False, separators=(",", ":")), file=stream, flush=True)
            print(seed, len(rows), flush=True)
    if hashes() != lock["sources"]:
        raise ValueError("Inputs changed during replay")
    grouped = groupby(sorted(rows, key=lambda x: x["group"]), key=lambda x: x["group"])
    result = dict(
        groups={k: summary(list(g)) for k, g in grouped},
        all=summary(rows),
        rows=profile_sweeps.sha(out / "rows.jsonl"),
        protocol=profile_sweeps.sha(out / "protocol.json"),
    )
    profile_sweeps.dump(out / "summary.json", result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--replicate", action="store_true")
    run(**vars(cli.parse_args()))
