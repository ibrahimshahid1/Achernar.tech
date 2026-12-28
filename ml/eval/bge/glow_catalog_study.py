"""Render independent sharp catalog and broad-pupil exposures for an IBR-80 replay."""

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import (
    glow_calibration,
    glow_motion,
    glow_pairs,
    glow_study,
    glow_witness,
    pupil_study,
)
from . import glow_catalog as catalog
from . import scenarios as sc

SEEDS = tuple(range(1828015401, 1828015417))
SHAPE = (384, 560)
CENTER = (SHAPE[1] / 2, SHAPE[0] / 2)
TARGET = 5
GUIDE_POSITIONS = ((125.0, 96.0), (170.0, 214.0), (310.0, 145.0), (381.0, 219.0), (416.0, 302.0))
# label, science geometry, sharp reference composition, stellar target truth
CASES = (
    ("stellar", "masked", "nominal", True),
    ("stellar_unmasked", "unmasked", "nominal", True),
    ("stellar_faint", "masked", "faint", True),
    ("stellar_reference_blend", "masked", "blend", True),
    ("stellar_few_anchors", "masked", "few", True),
    ("stellar_anchor_mismatch", "masked", "bad_anchors", True),
    ("stellar_transform_outside_model", "rotation", "nominal", True),
    ("co_moving_glow", "masked", "without_target", False),
    ("co_moving_spurious_close", "masked", "spurious_close", False),
    ("co_moving_spurious_far", "masked", "spurious_far", False),
    ("offset_moving_glow", "offset_field", "without_target", False),
    ("exact_coincidence_null", "masked", "nominal", False),
)


def transform(points, shift, theta, scale):
    params = scale * np.cos(theta), scale * np.sin(theta), *shift
    return catalog._project(points, CENTER, params)


def sharp_image(points, fluxes, noise, case, psf):
    sources = [(x, y, f, psf) for (x, y), f in zip(points, fluxes, strict=True)]
    x, y, f, _ = sources[TARGET]
    if case in {"without_target", "spurious_close", "spurious_far"}:
        del sources[TARGET]
        if case.startswith("spurious"):
            offset = 0.95 if case == "spurious_close" else 4.6
            sources.append((x + offset, y - 0.3, f * 0.85, psf))
    elif case == "faint":
        sources[TARGET] = x, y, 32.0, psf
    elif case == "blend":
        sources.append((x + 4.35, y - 0.1, 1.25 * f, psf))
    elif case == "few":
        sources = [sources[i] for i in (0, 2, TARGET, 8, 11)]
    elif case == "bad_anchors":
        for i in (0, 3, 7, 10, 11):
            a, b, flux, profile = sources[i]
            sources[i] = a + 1.65, b - 1.1, flux, profile
    signal, _ = sc.add_stars(SHAPE, sources)
    yy, xx = np.indices(SHAPE, dtype=float)
    sky = 1000.0 + 0.008 * xx + 0.013 * yy
    data = sky + signal + noise * np.sqrt(25.0 + 0.45 * signal)
    bad = np.zeros(SHAPE, dtype=bool)
    # Existing detector-invalid pixels, with no additional optical hardware.
    bad[25:28, 40:44] = True
    return data, bad


def broad_image(base, field_xy, radius_change, seeing, flux_scale, sky, bad, noise):
    sources = []
    for source, (x, y) in zip(base.sources, field_xy, strict=True):
        psf = dict(source.psf, r_out_px=source.psf["r_out_px"] + radius_change, sigma_seeing_px=seeing)
        sources.append((x, y, source.flux * flux_scale, psf))
    signal, truth = sc.add_stars(SHAPE, sources)
    frame = glow_study.observe(replace(base, sources=truth), sky, noise, mask=bad, signal=signal, photon=True)
    return frame


def point(item):
    return item["x"], item["y"]


def science_decisions(first, second, mask, coarse, seed):
    # The prior method uses independent disjoint guide-star measurements,
    # as in glow_witness_study. It reads no sharp target or field catalog.
    a, b = first[1], second[1]
    external = np.asarray(coarse[1]) - coarse[0]
    applied, refinement = glow_motion.refine_translation(a, b, external, glow_witness.POINTING_BOUND_PX)
    science = glow_pairs.confirm(a, b, mask, applied, measure_width=True)
    rng = np.random.default_rng([seed, 377012])
    guide_noise = rng.uniform(-0.20, 0.20, (2, len(GUIDE_POSITIONS), 2))
    guides = tuple(
        dict(zip(glow_witness.REFERENCE_IDS, map(tuple, GUIDE_POSITIONS + noise), strict=True))
        for noise in guide_noise
    )
    return science, applied, refinement, guides, external


def audit(first, second, scene, guide, sharp, coarse):
    a, b = first[1], second[1]
    science_xy = tuple(np.asarray([point(p) for p in peers], dtype=float).reshape(-1, 2) for peers in (a, b))
    proposed = [(i, j, "paired") for i, j in scene["votes"]]
    proposed += [(None, j, "masked") for j in scene["masked_hypotheses"]]
    votes = []
    for i, j, route in proposed:
        if not scene["accepted"]:
            continue
        tested = catalog.corroborate(
            sharp, science_xy, (None if i is None else point(a[i]), point(b[j])), coarse, CENTER
        )
        votes.append(
            {
                "first": i,
                "second": j,
                "route": route,
                "science": True,
                "guide": guide.accepted,
                "catalog": tested.accepted,
                "joint": guide.accepted and tested.accepted,
                "detail": asdict(tested),
            }
        )
    return votes


def outcome(frame, pupils, votes, true_target):
    matches = {i: (j, err, width) for i, j, err, width in pupil_study.audit(frame, pupils)["width"]}
    target = next((i for i, (j, err, _) in matches.items() if j == TARGET and err <= 1.5), None)
    proposals = [vote for vote in votes if vote["second"] == target]
    if not proposals:
        return {
            "target_detected": target is not None,
            "proposed": False,
            "reason": "science_did_not_propose",
            "science": False,
            "guide": False,
            "catalog": False,
            "joint": False,
            "accurate_width": False,
        }
    vote = proposals[0]
    return {
        "target_detected": True,
        "proposed": True,
        "reason": vote["detail"]["reason"],
        "route": vote["route"],
        "science": vote["science"],
        "guide": vote["guide"],
        "catalog": vote["catalog"],
        "joint": vote["joint"],
        "accurate_width": true_target and abs(matches[target][2]) <= 0.10,
        "width_error": matches[target][2],
        "matched_target_center_error_px": matches[target][1],
    }


def run_layout(seed):
    rng = np.random.default_rng([seed, 38701])
    base = glow_study.pupils(seed, SHAPE)
    sources = [
        replace(q, flux=max(q.flux, 1.6e5), psf=dict(q.psf, r_out_px=float(rng.uniform(27.0, 29.5))))
        for q in base.sources
    ]
    sources[TARGET] = replace(sources[TARGET], flux=6.0e5)
    base = replace(base, sources=sources)
    positions = np.asarray([(p.x, p.y) for p in base.sources])
    glow, dark, _ = glow_study.scene_glow(SHAPE, seed)
    empty = np.zeros(SHAPE, dtype=bool)
    pattern = glow_calibration.dark_pattern(*glow_study.stream_masters(dark, seed), empty)
    if pattern is None:
        raise RuntimeError("Synthetic dark split disagrees")
    sky = 1000.0 + glow
    sign = 1 if seed % 2 else -1
    shifts = np.array([rng.uniform(-1.0, 1.0, 2), [sign * rng.uniform(30.0, 33.0), rng.uniform(-4.0, 4.0)]])
    angles = rng.uniform(-0.0011, 0.0011, 2)
    scales = rng.uniform(0.9993, 1.0007, 2)
    error = rng.uniform(-0.75, 0.75, (2, 2))
    coarse = shifts + error
    seeing = rng.uniform(1.15, 1.55, 2)
    light = rng.uniform(0.91, 1.06, 2)
    step = rng.uniform(3.3, 3.9)
    sharp_flux = rng.uniform(1500.0, 4600.0, len(positions))
    sharp_psf = {"model": "moffat", "fwhm_px": float(rng.uniform(2.25, 2.8)), "beta": 3.5}
    sharp_noise = glow_study.read_draw(seed, 9, SHAPE)
    broad_noise = [glow_study.read_draw(seed, i, SHAPE) for i in range(2)]
    mask = empty.copy()
    u, v = map(round, positions[TARGET] + shifts[0])
    x = slice(u - 28, u - 16) if sign > 0 else slice(u + 17, u + 29)
    mask[v - 43 : v + 43, x] = True
    measured_science = {}
    measured_sharp = {}
    for label, geometry, sharp_case, true_target in CASES:
        if sharp_case not in measured_sharp:
            image, bad = sharp_image(positions, sharp_flux, sharp_noise, sharp_case, sharp_psf)
            measured_sharp[sharp_case] = (
                catalog.detect_sharp(image, bad),
                sc.sha256_array(image),
                sc.sha256_array(bad),
            )
        sharp, sharp_hash, sharp_mask_hash = measured_sharp[sharp_case]
        if geometry not in measured_science:
            use_mask = empty if geometry == "unmasked" else mask
            observations = []
            for i in range(2):
                current_shift = shifts[i].copy()
                if i == 1 and geometry == "offset_field":
                    current_shift[0] -= sign * 2.15
                theta = angles[i] + (0.013 if geometry == "rotation" else 0)
                field = transform(positions, current_shift, theta, scales[i])
                f = broad_image(base, field, step * i, seeing[i], light[i], sky, use_mask, broad_noise[i])
                _, broad, invalid, _ = glow_motion._catalogs(f, pattern)
                observations.append((f, broad, invalid))
            first, second = observations
            scene, applied, refinement, guides, external = science_decisions(
                first, second, use_mask, coarse, seed
            )
            guides = guides[0], {k: tuple(v + shifts[1] - shifts[0]) for k, v in guides[1].items()}
            guide = glow_witness.corroborate(
                *guides,
                external_xy=tuple(external),
                pupil_xy=applied,
                pupil_refined=refinement["reason"] == "refined",
            )
            measured_science[geometry] = first, second, scene, refinement, guide
        first, second, scene, refinement, guide = measured_science[geometry]
        votes = audit(first, second, scene, guide, sharp, coarse)
        target = outcome(second[0], second[1], votes, true_target)
        yield {
            "seed": seed,
            "case": label,
            "target_is_stellar": true_target,
            "inputs": {
                "sharp": sharp_hash,
                "sharp_mask": sharp_mask_hash,
                "first": first[0].input_hashes(),
                "second": second[0].input_hashes(),
            },
            "width_shift_px": scene["width_shift_px"],
            "science_field_accepted": scene["accepted"],
            "science_refinement": refinement["reason"],
            "guide_reason": guide.reason,
            "sharp_detections": len(sharp),
            "broad_detections": [len(first[1]), len(second[1])],
            "target": target,
            "proposals": votes,
        }


def summarize(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["case"]].append(row)
    arms = ("science", "guide", "catalog", "joint")
    out = {}
    for name, group in grouped.items():
        metrics = Counter()
        reasons = Counter()
        guide_reasons = Counter()
        for row in group:
            target = row["target"]
            real = row["target_is_stellar"]
            metrics.update(
                layouts=1,
                science_field_accepted=int(row["science_field_accepted"]),
                guide_field_accepted=int(row["guide_reason"] == "corroborated"),
                target_detected=int(target["target_detected"]),
                proposed=int(target["proposed"]),
            )
            for arm in arms:
                if target[arm]:
                    metrics[f"{arm}_accepts"] += 1
                    metrics[f"{arm}_correct_width_retained"] += int(real and target["accurate_width"])
                    metrics[f"{arm}_false_accepts"] += int(not real)
                else:
                    metrics[f"{arm}_abstentions"] += 1
            reasons[target["reason"]] += 1
            guide_reasons[row["guide_reason"]] += 1
        out[name] = dict(metrics, catalog_reasons=dict(reasons), guide_reasons=dict(guide_reasons))
    return out


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    paths = [
        Path(__file__),
        *(
            Path(module.__file__)
            for module in (
                catalog,
                glow_calibration,
                glow_motion,
                glow_pairs,
                glow_study,
                glow_witness,
                pupil_study,
                sc,
            )
        ),
    ]
    protocol = {
        "development_only": True,
        "runtime_eligible": False,
        "seed_list": SEEDS,
        "shape": SHAPE,
        "cases": CASES,
        "science_exposures": 2,
        "sharp_reference_exposures": 1,
        "extra_optical_mask": False,
        "software_invalid_strip": True,
        "decision_uses_injected_target_xy": False,
        "scoring": "target center within 1.5 px; effective stellar HFR within 10% for retention",
        "independent_unit": "layout; paired scenes share layout and noise",
        "source_hashes": {p.name: sha256(p.read_bytes()).hexdigest() for p in paths},
    }
    (output / "protocol.json").write_text(json.dumps(protocol, sort_keys=True, indent=2) + "\n")
    rows = []
    for seed in SEEDS:
        sample = list(run_layout(seed))
        stellar = next(x for x in sample if x["case"] == "stellar")
        alias = next(x for x in sample if x["case"] == "exact_coincidence_null")
        for key in ("inputs", "proposals", "guide_reason", "science_field_accepted"):
            if stellar[key] != alias[key]:
                raise RuntimeError(f"Optically indistinguishable null changed {key}")
        rows.extend(sample)
        print(f"Completed layout {seed}", flush=True)
    with (output / "rows.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    (output / "summary.json").write_text(json.dumps(summarize(rows), sort_keys=True, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)


if __name__ == "__main__":
    main()
