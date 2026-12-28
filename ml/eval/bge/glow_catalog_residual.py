"""Independent position-residual challenge for the sharp-catalog experiment."""

import json
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import glow_calibration, glow_motion, glow_study, glow_witness
from . import glow_catalog as catalog
from . import glow_catalog_study as study
from . import scenarios as sc

SEEDS = tuple(range(1828015501, 1828015517))
OFFSETS_PX = (0.0, 0.15, 0.30, 0.50, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0)
NOMINAL_JITTER_PX = 0.25
STRESS_JITTER_PX = 0.75
RESIDUAL_FLOOR_PX = 0.50
HOLDOUT_MULTIPLIER = 2.0


def residual_check(details):
    """Check one observed target residual per epoch after a compact match."""
    if details["reason"] != "catalog_position_corroborated":
        return {"accepted": False, "reason": details["reason"], "limits_px": []}
    distances = details["distances_px"]
    verified = details["registration"][-len(distances) :]
    limits = [
        min(
            catalog.MAX_TARGET_DISTANCE_PX,
            max(RESIDUAL_FLOOR_PX, HOLDOUT_MULTIPLIER * r["max_holdout_error_px"]),
        )
        for r in verified
    ]
    accepted = all(d <= limit for d, limit in zip(distances, limits, strict=True))
    return {
        "accepted": accepted,
        "reason": "residual_supported" if accepted else "target_residual_exceeds_limit",
        "limits_px": limits,
        "heldout_maxima_px": [r["max_holdout_error_px"] for r in verified],
        "distances_px": distances,
    }


def direction(rng):
    angle = rng.uniform(0.0, 2.0 * np.pi)
    return np.array([np.cos(angle), np.sin(angle)])


def render_sharp(points, flux, noise, psf, offset):
    ref_positions = points.copy()
    ref_positions[study.TARGET] += offset
    image, bad = study.sharp_image(ref_positions, flux, noise, "nominal", psf)
    return catalog.detect_sharp(image, bad), sc.sha256_array(image), sc.sha256_array(bad)


def layout(seed):
    rng = np.random.default_rng([seed, 39827])
    base = glow_study.pupils(seed, study.SHAPE)
    sources = [
        replace(q, flux=max(q.flux, 1.6e5), psf=dict(q.psf, r_out_px=float(rng.uniform(27.0, 29.5))))
        for q in base.sources
    ]
    sources[study.TARGET] = replace(sources[study.TARGET], flux=6.0e5)
    base = replace(base, sources=sources)
    positions = np.asarray([(p.x, p.y) for p in base.sources])
    glow, dark, _ = glow_study.scene_glow(study.SHAPE, seed)
    empty = np.zeros(study.SHAPE, dtype=bool)
    pattern = glow_calibration.dark_pattern(*glow_study.stream_masters(dark, seed), empty)
    if pattern is None:
        raise RuntimeError("Synthetic dark split disagrees")
    sign = 1 if seed % 2 else -1
    shifts = np.array([rng.uniform(-1.0, 1.0, 2), [sign * rng.uniform(30.0, 33.0), rng.uniform(-4.0, 4.0)]])
    angles = rng.uniform(-0.0011, 0.0011, 2)
    scales = rng.uniform(0.9993, 1.0007, 2)
    coarse = shifts + rng.uniform(-0.75, 0.75, (2, 2))
    seeing = rng.uniform(1.15, 1.55, 2)
    transmission = rng.uniform(0.91, 1.06, 2)
    step = rng.uniform(3.3, 3.9)
    sharp_flux = rng.uniform(1500.0, 4600.0, len(positions))
    sharp_psf = {"model": "moffat", "fwhm_px": float(rng.uniform(2.25, 2.8)), "beta": 3.5}
    sharp_noise = glow_study.read_draw(seed, 9, study.SHAPE)
    science_noise = [glow_study.read_draw(seed, i, study.SHAPE) for i in range(2)]
    vectors = np.array([direction(rng), direction(rng)])
    nominal_jitter = vectors * (NOMINAL_JITTER_PX * np.sqrt(rng.random((2, 1))))
    stress_jitter = vectors * STRESS_JITTER_PX
    offset_direction = direction(rng)
    mask = empty.copy()
    u, v = map(round, positions[study.TARGET] + shifts[0])
    x = slice(u - 28, u - 16) if sign > 0 else slice(u + 17, u + 29)
    mask[v - 43 : v + 43, x] = True

    def broad_pair(jitter):
        observations = []
        for i in range(2):
            field = study.transform(positions, shifts[i], angles[i], scales[i])
            field[study.TARGET] += jitter[i]
            frame = study.broad_image(
                base, field, step * i, seeing[i], transmission[i], 1000.0 + glow, mask, science_noise[i]
            )
            _, broad, invalid, _ = glow_motion._catalogs(frame, pattern)
            observations.append((frame, broad, invalid))
        first, second = observations
        science, applied, refinement, guides, external = study.science_decisions(
            first, second, mask, coarse, seed
        )
        second_guides = {key: tuple(value + shifts[1] - shifts[0]) for key, value in guides[1].items()}
        guide = glow_witness.corroborate(
            guides[0],
            second_guides,
            external_xy=tuple(external),
            pupil_xy=applied,
            pupil_refined=refinement["reason"] == "refined",
        )
        return first, second, science, guide

    nominal = broad_pair(nominal_jitter)
    stress = broad_pair(stress_jitter)
    sharp = render_sharp(positions, sharp_flux, sharp_noise, sharp_psf, np.zeros(2))

    def evaluate(label, is_stellar, data, sharp_input, offset=None):
        first, second, science, guide = data
        ref, sharp_hash, sharp_mask_hash = sharp_input
        proposals = study.audit(first, second, science, guide, ref, coarse)
        for candidate in proposals:
            candidate["scaled"] = residual_check(candidate["detail"])
        target = study.outcome(second[0], second[1], proposals, is_stellar)
        target_position = second[0].sources[study.TARGET]
        matched = [
            p
            for p in proposals
            if np.linalg.norm(
                np.asarray(study.point(second[1][p["second"]])) - [target_position.x, target_position.y]
            )
            <= 1.5
        ]
        if target["proposed"] and len(matched) != 1:
            raise RuntimeError("Target proposal must be uniquely matched in the scoring data")
        assessment = matched[0]["scaled"] if target["proposed"] else residual_check(target)
        target.update(scaled=target["guide"] and assessment["accepted"], scaled_assessment=assessment)
        return {
            "seed": seed,
            "case": label,
            "offset_px": offset,
            "target_is_stellar": is_stellar,
            "inputs": {
                "sharp": sharp_hash,
                "sharp_mask": sharp_mask_hash,
                "broad": [first[0].input_hashes(), second[0].input_hashes()],
            },
            "target": target,
            "proposals": proposals,
        }

    stellar = evaluate("stellar_nominal_jitter", True, nominal, sharp)
    exact = evaluate("exact_coincidence_null", False, nominal, sharp, offset=0.0)
    for key in ("inputs", "proposals"):
        if stellar[key] != exact[key]:
            raise RuntimeError(f"Pixel-identical null changed {key}")
    yield stellar
    yield exact
    yield evaluate("stellar_stress_jitter", True, stress, sharp)
    for offset in OFFSETS_PX[1:]:
        reference = render_sharp(positions, sharp_flux, sharp_noise, sharp_psf, offset * offset_direction)
        yield evaluate("spurious_offset", False, nominal, reference, offset=offset)


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        offset = row["offset_px"]
        key = f"{row['case']}/{offset:.2f}" if row["case"] == "spurious_offset" else row["case"]
        groups[key].append(row)
    output = {}
    for name, group in groups.items():
        counts = Counter()
        reasons = Counter()
        diagnostics = []
        for row in group:
            target = row["target"]
            measured = target["scaled_assessment"]
            counts.update(layouts=1, proposed=int(target["proposed"]))
            for method in ("guide", "joint", "scaled"):
                if target[method]:
                    counts[f"{method}_accepted"] += 1
                    counts[f"{method}_accurate_width_retained"] += int(target["accurate_width"])
                    counts[f"{method}_false_accepts"] += int(not row["target_is_stellar"])
                else:
                    counts[f"{method}_declined"] += 1
            if measured["limits_px"]:
                diagnostics.append(
                    (
                        measured["distances_px"][-1],
                        measured["heldout_maxima_px"][-1],
                        measured["limits_px"][-1],
                    )
                )
            reasons[measured["reason"]] += 1
            for p in row["proposals"]:
                if p["route"] == "paired":
                    counts["peer_guide"] += int(p["guide"])
                    counts["peer_joint"] += int(p["joint"])
                    counts["peer_scaled"] += int(p["guide"] and p["scaled"]["accepted"])
        output[name] = dict(
            counts,
            scaled_reasons=dict(reasons),
            medians_distance_holdout_limit_px=np.median(diagnostics, axis=0).tolist()
            if diagnostics
            else None,
        )
    return output


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    paths = [
        Path(__file__),
        *(Path(module.__file__) for module in (catalog, study, glow_motion, glow_study, glow_witness, sc)),
    ]
    protocol = {
        "development_only": True,
        "runtime_eligible": False,
        "seeds": SEEDS,
        "offsets_px": OFFSETS_PX,
        "masked_target": True,
        "new_optical_mask": False,
        "independent_unit": "layout",
        "target_only_nominal_jitter_disk_px": NOMINAL_JITTER_PX,
        "stellar_stress_jitter_px": STRESS_JITTER_PX,
        "directions": "fresh per layout; offset direction shared across levels",
        "max_residual_rule": "min(2 px, max(floor, multiplier * largest held-out residual))",
        "floor_px": RESIDUAL_FLOOR_PX,
        "multiplier": HOLDOUT_MULTIPLIER,
        "sha256_sources": {p.name: sha256(p.read_bytes()).hexdigest() for p in paths},
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    rows = []
    for seed in SEEDS:
        rows.extend(layout(seed))
        print(f"Completed layout {seed}", flush=True)
    with (output / "rows.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    (output / "summary.json").write_text(json.dumps(summarize(rows), sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
