"""Compare companion policies on synthetic development exposures only."""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

import numpy as np

from . import companions
from . import metrics
from . import profile_sweeps as io
from . import pupil_companions as pc
from . import pupil_photometry as prior
from . import scenarios as sc

RADII = (18, 26, 34)
RATIOS = (0.0, 0.06, 0.12, 0.22, 0.35, 1.0)
DISTANCES = (0.45, 0.65, 1.0, 1.8, 3.0)
CONTRASTS = ("static", "growth", "dimming", "dimming_growth")
DEVELOPMENT = (1726470201, 1726470202)
REPEAT = (1726471201, 1726471202)


def images(seed, index, radius, ratio, distance, varied, kind="doublet"):
    """Render independent noise over a common field and known station offsets."""
    rng = np.random.default_rng([seed, index, 1297])
    h, w = 440, 660
    obstruction = rng.uniform(0.22, 0.40)
    seeing = rng.uniform(0.95, 1.90)
    angle = rng.uniform(0.0, np.pi / 2)
    vane_count = int(rng.choice([3, 4]))
    thickness = rng.uniform(0.009, 0.019)
    noise = rng.uniform(8.0, 14.0)
    geometry = []
    for i in range(pc.pairs.PAIRS):
        center = np.array([110 + 220 * (i % 3), 110 + 220 * (i // 3)])
        center = center + rng.uniform(-10 if varied else -4, 10 if varied else 4, 2)
        theta = rng.uniform(0, 2 * np.pi)
        separation = distance * radius * rng.uniform(0.92, 1.08)
        offset = 0.5 * separation * np.array([np.cos(theta), np.sin(theta)])
        if varied:
            # Reserve the largest rendered pupil, seeing wings, and the
            # station offset before placing either member of the doublet.
            margin = radius + 4.0 + 0.85 + 5.0 * seeing + 2.0 + 0.55 + 0.05
            limits = margin + abs(offset)
            center = np.clip(center, limits, np.array([w - 1, h - 1]) - limits)
        flux = rng.uniform(350000, 550000)
        secondary_ratio = min(1.0, ratio * rng.uniform(0.90, 1.10))
        for position, brightness in ((center - offset, flux), (center + offset, flux * secondary_ratio)):
            geometry.append(
                (
                    position,
                    brightness,
                    rng.uniform(-0.85, 0.85) if varied else 0.0,
                    rng.uniform(0.04, 0.16) if varied else 0.0,
                    rng.uniform(-0.65, 0.65, 2).tolist() if varied else (0.0, 0.0),
                )
            )
    yy, xx = np.indices((h, w), dtype=np.float32)
    gx, gy = rng.uniform(-0.25, 0.25, 2)
    sky = 1100 + gx * (xx - w / 2) + gy * (yy - h / 2)
    if varied:
        sky += rng.uniform(3, 18) * ((xx - w / 2) / (w / 2)) ** 2
    conditions = ((0, False), (0, False), (4, False), (0, True), (4, True))
    for station, (delta, dim) in enumerate(conditions):
        if kind != "doublet" and station not in (0, 1, 2):
            continue
        drift = rng.uniform(-0.55, 0.55, 2) if station else np.zeros(2)
        stars = []
        if kind != "blank":
            for i, (center, flux, variation, modulation, offset) in enumerate(geometry):
                if flux == 0:
                    continue
                factor = 1.0
                if dim:
                    # Some pairs lose both components, others lose the
                    # secondary only. Defocus and flux are crossed inputs.
                    factor = 0.43 if i % 4 != 2 else 0.94
                psf = sc._pupil_psf(
                    radius + delta + variation, obstruction, seeing,
                    vane_count, thickness, angle, modulation, angle, offset,
                )
                stars.append((*(center + drift), flux * factor, psf))
        f = sc._v2_frame(
            f"dev_companion_{seed}_{index}_{station}",
            "Synthetic station-pair development",
            seed, index * 5 + station, sc.SPLIT_DEV, "dev_companions",
            stars, {}, w, h, sky=sky, sigma_adu=noise, starless=not stars,
        )
        if any(
            s.saturated or min(s.x, s.y, w - 1 - s.x, h - 1 - s.y) < s.render_radius_px
            for s in f.sources
        ):
            raise ValueError("A truth stamp was clipped or saturated")
        if kind in ("shells", "changing_shells"):
            # A shell impostor can agree with the apparent morphology
            # of both real stars and their change across positions.
            if kind == "shells" and delta:
                continue
            f.sources = []
        yield f


def _observations(frame, rows, secondaries):
    audit = pc.shapes.audit(frame, rows)
    measurements = []
    for i, truth, center_error, width_error in audit["width"]:
        p, s = rows[i], frame.sources[truth]
        measurements.append(dict(
            id=truth, secondary=truth in secondaries, center_px=center_error, hfr_error=width_error,
            flux_error=None if "flux_adu" not in p else p["flux_adu"] / s.flux_rendered - 1.0,
            transferred=p.get("transferred", False),
        ))
    return dict(raw=rows, proposed=audit), dict(
        truth=len(frame.sources), detections=len(rows), unmatched=audit["miss"],
        transferred=sum(p.get("transferred", False) for p in rows), measurements=measurements,
    )


def _change(first, second, frames, growing):
    old = pc.verified_change(first, second, growing)
    a, b = first["raw"], second["raw"]
    decision = pc.search.change(a, b)
    estimate = decision["shift_px"]
    actual = [
        q.hfr_true_px - p.hfr_true_px
        for p, q in zip(frames[0].sources, frames[1].sources, strict=True)
        if q.hfr_true_px is not None and p.hfr_true_px is not None
    ]
    truth = float(np.median(actual)) if actual else None
    # The published 'verified' metric accepts any positive shift backed by
    # accurate absolute widths. Also check the estimated change magnitude.
    links = metrics.match_greedy(
        [(p["x"], p["y"]) for p in a], [(p["x"], p["y"]) for p in b], [3.0] * len(b)
    )
    identity = [
        {i: j for i, j, distance, _ in rec["proposed"]["width"] if distance <= 1.5}
        for rec in (first, second)
    ]
    shifts = [b[j]["hfr_px"] - a[i]["hfr_px"] for i, j, _ in links]
    shift_errors = [
        shift - actual[identity[0][i]]
        for (i, j, _), shift in zip(links, shifts, strict=True)
        if actual and i in identity[0] and identity[1].get(j) == identity[0][i]
    ]
    return dict(
        old, **decision, truth_shift_px=truth, identity_links=len(shift_errors),
        magnitude_verified=int(old["verified"] and abs(estimate - truth) <= 0.75),
        shift_errors_px=shift_errors,
    )


def compare_frames(first, second, a, b, growing, secondaries):
    for frame in (first, second):
        if frame.metadata.get("split") != sc.SPLIT_DEV:
            raise ValueError("Expected development inputs")
    exposures = a, b
    baseline = tuple(e.supplemented() for e in exposures)
    published = tuple(prior.paired_widths(rows, e.joint) for rows, e in zip(baseline, exposures, strict=True))
    forced = companions.compare(*exposures)
    results = {}
    frames = first, second
    for name, catalogues, votes in (
        ("supplemented", baseline, baseline),
        ("published", published, published),
        ("symmetric", companions.symmetric_widths(exposures), None),
        ("forced", forced.catalogues, forced.votes()),
        ("strict", forced.catalogues, forced.votes(strict=True)),
    ):
        image_quality = [
            _observations(f, rows, secondaries)[1]
            for f, rows in zip(frames, catalogues, strict=True)
        ]
        decisions = [
            dict(raw=rows, proposed=pc.shapes.audit(f, rows))
            for f, rows in zip(frames, catalogues if votes is None else votes, strict=True)
        ]
        seen = [
            {row["id"] for row in image["measurements"] if row["secondary"] and row["center_px"] <= 1.5}
            for image in image_quality
        ]
        results[name] = dict(
            image_quality=image_quality, change=_change(*decisions, frames, growing),
            secondary_availability=dict(
                both=len(seen[0] & seen[1]), first_only=len(seen[0] - seen[1]),
                second_only=len(seen[1] - seen[0]), neither=len(secondaries - seen[0] - seen[1]),
            ),
        )
    return dict(methods=results, pair_decisions=forced.pairs)


def _exposure(f):
    if f.metadata.get("split") != sc.SPLIT_DEV:
        raise ValueError("Expected development inputs")
    return companions.Exposure.measure(f.image, pc.study.pm.variant_unusable_mask(f.image, f.masks))


def trial(key, frames, contrasts):
    measured = list(map(_exposure, frames))
    secondary = set(range(1, 12, 2)) if len(frames[0].sources) == 12 else set()
    result = {}
    for index, contrast in enumerate(contrasts, start=1):
        result[contrast] = compare_frames(
            frames[0], frames[index], measured[0], measured[index],
            contrast in ("growth", "dimming_growth") and bool(frames[0].sources), secondary,
        )
    return dict(**key, inputs=[f.input_hashes() for f in frames], contrasts=result)


def _summary(rows, contrast):
    subset = [r["contrasts"][contrast] for r in rows if contrast in r["contrasts"]]
    if not subset:
        return None

    def distribution(numbers):
        return None if not numbers else {
            "median": float(np.median(numbers)), "p95": float(np.quantile(numbers, 0.95)),
        }

    def images_metric(images):
        observations = [x for image in images for x in image["measurements"]]
        transfers = [x for x in observations if x["transferred"]]
        flux_errors = [abs(x["flux_error"]) for x in observations if x["flux_error"] is not None]
        accurate = [x for x in observations if x["center_px"] <= 1.5 and abs(x["hfr_error"]) <= 0.10]
        return dict(
            frames=len(images), truth=sum(x["truth"] for x in images),
            detections=sum(x["detections"] for x in images),
            unmatched=sum(x["unmatched"] for x in images), matched=len(observations),
            accurate=len(accurate), secondaries=sum(x["secondary"] for x in observations),
            accurate_secondaries=sum(x["secondary"] for x in accurate),
            transferred=sum(x["transferred"] for x in images), matched_transfers=len(transfers),
            accurate_transfers=sum(x["transferred"] for x in accurate),
            flux_measured=len(flux_errors),
            absolute_hfr_error=distribution([abs(x["hfr_error"]) for x in observations]),
            absolute_flux_error=distribution(flux_errors),
            center_error_px=distribution([x["center_px"] for x in observations]),
        )

    methods = {}
    for name in subset[0]["methods"]:
        results = [q["methods"][name] for q in subset]
        changes = [q["change"] for q in results]
        errors = [abs(q["shift_px"] - q["truth_shift_px"]) for q in changes
                  if q["shift_px"] is not None and q["truth_shift_px"] is not None]
        methods[name] = dict(
            first=images_metric([r["image_quality"][0] for r in results]),
            second=images_metric([r["image_quality"][1] for r in results]),
            change={key: sum(c[key] for c in changes) for key in (
                "correct", "false", "decline", "verified", "magnitude_verified", "uncertain",
                "links", "identity_links",
            )},
            refusal_reasons=dict(Counter(q["reason"] for q in changes if q["reason"])),
            absolute_estimate_error_px=distribution(errors),
            secondary_availability={
                key: sum(r["secondary_availability"][key] for r in results)
                for key in ("both", "first_only", "second_only", "neither")
            },
        )
        if name != "supplemented":
            prior_results = [r["methods"]["supplemented"] for r in subset]
            methods[name]["growth_transitions"] = dict(Counter(
                f"{a['change']['magnitude_verified']}→{b['change']['magnitude_verified']}"
                for a, b in zip(prior_results, results, strict=True)
            ))
    pair_events = [event for r in subset for event in r["pair_decisions"]]
    return dict(
        cases=len(subset), methods=methods,
        pair_decisions=dict(Counter(event["decision"] for event in pair_events)),
        fit_failures=dict(Counter(
            reason for event in pair_events for reason in event.get("fit_reasons", []) if reason
        )),
    )


def summary(rows):
    star_fields = [r for r in rows if r["kind"] in ("doublet", "historical")]
    groups = {"all_star_fields": star_fields}
    for key in ("ratio", "radius", "distance", "kind"):
        fields = rows if key == "kind" else star_fields
        for value in sorted({r[key] for r in fields if key in r}):
            groups[f"{key}={value}"] = [r for r in fields if r.get(key) == value]
    return {
        group: {c: _summary(subset, c) for c in CONTRASTS}
        for group, subset in groups.items()
    }


def _sources():
    module = Path(__file__).parent
    return {str(p.relative_to(module)): io.sha(p) for p in sorted(module.rglob("*.py"))}


def run(output, draw, archive=None, quick=False):
    output.mkdir(parents=True, exist_ok=False)
    protocol = dict(
        research_only=True, runtime_eligible=False, draw=draw, quick=quick,
        radii=RADII, ratios=RATIOS, distances=DISTANCES, sources=_sources(),
        grid_size=len(RADII) * len(RATIOS) * len(DISTANCES),
    )
    if draw == "archive":
        if archive is None:
            raise ValueError("Expected an archived photo-detail.json")
        protocol["archive_sha256"] = io.sha(archive)
        specifications = json.loads(archive.read_text())
        trials = []
        for r in specifications:
            key = {k: r[k] for k in ("seed", "index", "radius", "ratio", "spacing")}
            trials.append((dict(key, distance=key["spacing"], kind="historical"), key, ("static", "growth")))
    else:
        seeds = DEVELOPMENT if draw == "design" else REPEAT
        protocol["seeds"] = seeds
        trials = []
        for seed in seeds[:1] if quick else seeds:
            grid = product(RADII, RATIOS, DISTANCES)
            for i, (radius, ratio, distance) in enumerate(grid):
                if quick and not (radius == 26 and distance in (0.45, 0.65, 1.0)):
                    continue
                key = dict(seed=seed, index=i, radius=radius, ratio=ratio, distance=distance, kind="doublet")
                trials.append((key, key, CONTRASTS))
            for i, kind in enumerate(("blank", "shells", "changing_shells"), start=101):
                for r in RADII:
                    key = dict(seed=seed, index=i * 100 + r, radius=r, ratio=0.35, distance=0.65, kind=kind)
                    names = ("static",) if kind == "shells" else ("static", "growth")
                    trials.append((key, key, names))
    protocol["trials"] = len(trials)
    io.dump(output / "protocol.json", protocol)
    rows = []
    with (output / "cases.jsonl").open("x") as stream:
        for key, args, contrasts in trials:
            frames = list(pc.study.varied(**args) if draw == "archive" else images(**args, varied=draw == "repeat"))
            row = trial(key, frames, contrasts)
            rows.append(row)
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=stream, flush=True)
    if _sources() != protocol["sources"]:
        raise ValueError("Source files changed during the experiment")
    io.dump(output / "summary.json", summary(rows))
    io.dump(
        output / "hashes.json",
        {name: io.sha(output / name) for name in ("protocol.json", "cases.jsonl", "summary.json")},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--draw", required=True, choices=("archive", "design", "repeat"))
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--quick", action="store_true")
    run(**vars(parser.parse_args()))
