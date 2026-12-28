"""Paired synthetic feasibility study of coded-pupil observations."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy import ndimage

from . import glow_identity as identity
from . import scenarios

SEEDS = {"design": tuple(range(128802101, 128802107)), "development": tuple(range(128802141, 128802189))}
SHAPE = (284, 284)
TILE_CENTERS = ((71, 71), (213, 71), (71, 213), (213, 213))
SATURATION_ADU = 4095.0
EXPOSURE_S = 1.0
READOUT_S = 0.5
GAIN_SETTING = 800
BRIGHTNESS_ADU = ((4.5, 8.0), (12.0, 27.0), (42.0, 100.0))


def _pupil_truth(rng, center, radius):
    x, y = np.asarray(center) + rng.uniform(-3.2, 3.2, 2)
    return identity.Pupil(float(x), float(y), radius * float(rng.uniform(0.96, 1.04)))


def _pupil_observed(rng, p):
    # A surrogate for geometry offered by the upstream broad-pupil detector.
    # No hidden centroid or radius is supplied to the measurement routine.
    return identity.Pupil(
        p.x + float(rng.uniform(-1.45, 1.45)),
        p.y + float(rng.uniform(-1.45, 1.45)),
        p.radius * float(rng.uniform(0.965, 1.035)),
    )


def _profiles(rng, pupil, peak, seeing):
    cover, left, top, _ = scenarios.pupil_shadow_coverage(
        pupil.x,
        pupil.y,
        pupil.radius,
        float(rng.uniform(0.25, 0.35)),
        seeing,
        n_vanes=int(rng.integers(3, 5)),
        vane_width_frac=float(rng.uniform(0.006, 0.014)),
        vane_angle_rad=float(rng.uniform(0.0, 2.0 * np.pi)),
        modulation=float(rng.uniform(0.03, 0.29)),
        modulation_angle_rad=float(rng.uniform(0.0, 2.0 * np.pi)),
        hole_offset_px=tuple(rng.uniform(-2.5, 2.5, 2)),
    )
    patch = np.s_[top : top + cover.shape[0], left : left + cover.shape[1]]
    yy, xx = np.mgrid[patch]
    azimuth = np.arctan2(yy - pupil.y, xx - pupil.x)
    return patch, peak * cover, azimuth


def _sources(profiles, phase, state, seeing, target_kind):
    result = np.zeros(SHAPE, dtype=np.float32)
    for index, (patch, profile, azimuth) in enumerate(profiles):
        local_angle, handedness = phase[index]
        natural = profile
        if state != "open":
            target_shift = {"shifted_ghost": np.pi / 6.0, "near_code_ghost": np.pi / 30.0}.get(
                target_kind, 0.0
            )
            if index != 0:
                target_shift = 0.0
            coordinate = np.mod(handedness * (azimuth - local_angle - target_shift) * (6.0 / np.pi), 12.0)
            # Complementary masks transmit ~96.5% in open sectors and ~3.5%
            # in blocked sectors. Apply the attenuation before seeing blur.
            open_in_a = np.isin(coordinate.astype(int), identity.OPEN_SECTORS)
            transmission = 0.035 + 0.93 * (open_in_a if state == "A" else ~open_in_a)
            natural = transmission * profile
            if index == 0:
                if target_kind == "detector_shell":
                    natural = profile
                elif target_kind == "scalar_state_mimic":
                    natural = (0.79 if state == "A" else 0.21) * profile
                elif target_kind == "quarter_optical":
                    natural = 0.25 * natural + 0.75 * profile
                elif target_kind == "mostly_optical":
                    natural = 0.82 * natural + 0.18 * profile
        result[patch] += ndimage.gaussian_filter(natural, seeing, mode="constant", truncate=5.0)
    return result


def _hash_array(array):
    digest = sha256()
    digest.update(str((array.shape, array.dtype.str)).encode())
    digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def _frame_digest(frame):
    if frame is None:
        return None
    encoded = json.dumps(
        (
            frame.state,
            frame.midpoint_s,
            frame.exposure_s,
            frame.gain_setting,
            _hash_array(frame.image),
            _hash_array(frame.excluded),
        ),
        separators=(",", ":"),
        allow_nan=False,
    )
    return sha256(encoded.encode()).hexdigest()


def _case(layout, brightness, cohort, truth, open_frame, coded, target, references, alignment):
    result = identity.assess(
        open_frame, coded, target, references, alignment=alignment, saturation_adu=SATURATION_ADU
    )
    observed = {
        "open": _frame_digest(open_frame),
        "coded": [_frame_digest(frame) for frame in coded],
        "target": asdict(target),
        "references": [asdict(p) for p in references],
        "alignment": asdict(alignment),
    }
    return {
        "layout": layout,
        "brightness": brightness,
        "cohort": cohort,
        "observed": observed,
        "result": dict(
            asdict(result), optical_response=result.optical_response, stellar_identity=result.stellar_identity
        ),
        # Truth is attached only after measuring and hashing the inputs.
        "scorer": {
            "stellar_target": truth,
            "offered_targets": 1,
            "retained_true_by_optical_response": int(truth and result.optical_response),
            "false_if_used_as_stellar_admission": int(not truth and result.optical_response),
            "astronomical_identity_admissions": int(result.stellar_identity is not None),
        },
        "additional_exposures_required": len(identity.SEQUENCE),
        "additional_exposures_received": sum(frame is not None for frame in coded),
    }


def trials(seed, brightness):
    scene_rng, measure_rng, noise_rng = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)
    ]
    scene_radius = float(scene_rng.uniform(34.0, 44.0))
    pupils = tuple(_pupil_truth(scene_rng, p, scene_radius) for p in TILE_CENTERS)
    proposed = tuple(_pupil_observed(measure_rng, p) for p in pupils)
    seeing = float(scene_rng.uniform(1.1, 1.75))
    peaks = [
        float(scene_rng.uniform(*BRIGHTNESS_ADU[brightness])),
        *scene_rng.uniform(25.0, 59.0, len(pupils) - 1),
    ]
    profiles = tuple(_profiles(scene_rng, pupil, peak, seeing) for pupil, peak in zip(pupils, peaks))
    alignment = identity.Alignment(float(scene_rng.uniform(-np.pi, np.pi)), (1, -1)[seed % 2])
    phase = tuple(
        (alignment.angle_rad + float(scene_rng.uniform(-0.045, 0.045)), alignment.handedness) for _ in pupils
    )
    midpoints = np.r_[0.0, np.cumsum(scene_rng.uniform(1.52, 2.02, 4))]
    seeing_draws = [seeing, *(seeing + scene_rng.uniform(-0.26, 0.26, len(identity.SEQUENCE)))]
    transparency = scene_rng.uniform(0.99, 1.01, 5) * (1.0 + scene_rng.uniform(-0.022, 0.022) * midpoints)
    yy, xx = np.indices(SHAPE, dtype=np.float32)
    x = (xx - SHAPE[1] / 2) / SHAPE[1]
    y = (yy - SHAPE[0] / 2) / SHAPE[0]
    bias = 910.0 + 80.0 * np.exp(-((x + 0.28) ** 2 + (y - 0.21) ** 2) / 0.12)
    bias += 9.0 * np.sin(6.0 * x + 2.0 * y)
    optic_sky = 63.0 + 20.0 * x - 17.0 * y + 10.0 * x * y
    additive_drift = scene_rng.uniform(0.7, 1.6) * (1.0 + 2.0 * x - 1.8 * y)
    read_draw = noise_rng.standard_normal((len(midpoints), *SHAPE))
    read_noise = float(scene_rng.uniform(2.1, 3.5))
    dead = noise_rng.random(SHAPE) < 0.0015

    def frame(epoch, state, kind="star"):
        source = transparency[epoch] * _sources(profiles, phase, state, seeing_draws[epoch], kind)
        sky = optic_sky * (1.0 if state == "open" else 0.5)
        detector = bias + midpoints[epoch] * additive_drift
        noise = np.sqrt(read_noise**2 + 0.22 * (source + sky)) * read_draw[epoch]
        image = np.rint(np.clip(detector + sky + source + noise, 0.0, SATURATION_ADU)).astype(np.uint16)
        return identity.Frame(state, float(midpoints[epoch]), image, dead, EXPOSURE_S, GAIN_SETTING)

    unmasked = frame(0, "open")
    positive = tuple(frame(i, state) for i, state in enumerate(identity.SEQUENCE, 1))
    target, *references = proposed
    positives = (
        ("stellar", unmasked, positive, references, alignment),
        ("missing_epoch", unmasked, (positive[0], None, *positive[2:]), references, alignment),
        ("missing_reference", unmasked, positive, references[:-1], alignment),
        (
            "wrong_mask_metadata",
            unmasked,
            (replace(positive[0], state="B"), *positive[1:]),
            references,
            alignment,
        ),
        (
            "timing_invalid",
            unmasked,
            (*positive[:-1], replace(positive[-1], midpoint_s=25.0)),
            references,
            alignment,
        ),
        (
            "gain_changed",
            unmasked,
            (replace(positive[0], gain_setting=1600), *positive[1:]),
            references,
            alignment,
        ),
        (
            "wrong_phase",
            unmasked,
            positive,
            references,
            replace(alignment, angle_rad=alignment.angle_rad + np.pi / 6.0),
        ),
    )
    for cohort, open_frame, coded, refs, registered in positives:
        yield _case(seed, brightness, cohort, True, open_frame, coded, target, refs, registered)

    negatives = (
        "detector_shell",
        "scalar_state_mimic",
        "shifted_ghost",
        "near_code_ghost",
        "quarter_optical",
        "mostly_optical",
    )
    for kind in negatives:
        coded = tuple(frame(i, state, kind) for i, state in enumerate(identity.SEQUENCE, 1))
        yield _case(seed, brightness, kind, False, unmasked, coded, target, references, alignment)
        if kind == "mostly_optical":
            yield _case(
                seed, brightness, "blended_stellar", True, unmasked, coded, target, references, alignment
            )

    # The physical label alone changes. This includes all reference pixels and
    # metadata. It is an exact observational null, not an ordinary detector glow.
    yield _case(
        seed, brightness, "identical_optical_ghost", False, unmasked, positive, target, references, alignment
    )

    side = (-1, 1)[seed % 2]
    strip = (
        (np.abs(yy - target.y) <= 50.0) & (side * (xx - target.x) > 12.0) & (side * (xx - target.x) < 25.0)
    )
    blocked = (
        (xx > target.x)
        & (np.abs(xx - target.x) < 1.10 * target.radius)
        & (np.abs(yy - target.y) < 1.10 * target.radius)
    )
    target_ring = np.hypot(xx - target.x, yy - target.y) >= 0.42 * target.radius
    target_ring &= np.hypot(xx - target.x, yy - target.y) <= 0.92 * target.radius
    target_crop = (np.abs(xx - target.x) < 1.51 * target.radius) & (
        np.abs(yy - target.y) < 1.51 * target.radius
    )

    def mask_frame(item, mask):
        return replace(item, excluded=item.excluded | mask)

    strip_open = mask_frame(unmasked, strip)
    strip_stellar = tuple(mask_frame(item, strip) for item in positive)
    strip_shell = tuple(
        mask_frame(frame(i, state, "detector_shell"), strip) for i, state in enumerate(identity.SEQUENCE, 1)
    )
    yield _case(
        seed, brightness, "strip_stellar", True, strip_open, strip_stellar, target, references, alignment
    )
    yield _case(
        seed,
        brightness,
        "strip_detector_shell",
        False,
        strip_open,
        strip_shell,
        target,
        references,
        alignment,
    )
    yield _case(
        seed,
        brightness,
        "missing_polarity_support",
        True,
        unmasked,
        tuple(mask_frame(item, blocked) for item in positive),
        target,
        references,
        alignment,
    )
    clipped = tuple(
        replace(item, image=np.where(target_ring, SATURATION_ADU, item.image)) for item in positive
    )
    yield _case(seed, brightness, "clipped_target", True, unmasked, clipped, target, references, alignment)

    def increase_noise(epoch, item):
        # Degraded target ROI in the coded images only. The same open science
        # proposal and reference observations are still available.
        altered = item.image.astype(float) + 42.0 * read_draw[epoch]
        return replace(item, image=np.where(target_crop, np.clip(altered, 0.0, SATURATION_ADU), item.image))

    noisy = tuple(increase_noise(i, item) for i, item in enumerate(positive, 1))
    yield _case(seed, brightness, "high_target_noise", True, unmasked, noisy, target, references, alignment)
    misregistered = (replace(positive[0], image=np.roll(positive[0].image, 15, axis=1)), *positive[1:])
    yield _case(
        seed, brightness, "misregistered_epoch", True, unmasked, misregistered, target, references, alignment
    )


def verify_pairs(rows):
    groups = defaultdict(dict)
    for row in rows:
        groups[row["layout"]][row["cohort"]] = row
    for group in groups.values():
        for real_name, alias_name in (
            ("stellar", "identical_optical_ghost"),
            ("blended_stellar", "mostly_optical"),
        ):
            real, null = group[real_name], group[alias_name]
            if real["observed"] != null["observed"] or real["result"] != null["result"]:
                raise ValueError("The exact optical null changed an observable or a decision")
            if real["scorer"]["stellar_target"] == null["scorer"]["stellar_target"]:
                raise ValueError("The exact optical null needs opposite truth")
        real = group["stellar"]
        for name in (
            "detector_shell",
            "scalar_state_mimic",
            "shifted_ghost",
            "near_code_ghost",
            "quarter_optical",
            "mostly_optical",
        ):
            if group[name]["observed"]["open"] != real["observed"]["open"]:
                raise ValueError("The hard negative changed the offered open science image")
        if group["strip_stellar"]["observed"]["open"] != group["strip_detector_shell"]["observed"]["open"]:
            raise ValueError("The strip pair changed the offered open science image")


def summarize(rows):
    totals, reasons = defaultdict(Counter), defaultdict(Counter)
    for row in rows:
        for group in (row["cohort"], f"{row['cohort']}/brightness_{row['brightness']}"):
            score = row["scorer"]
            totals[group].update(score)
            totals[group]["false_targets_offered"] += int(not score["stellar_target"])
            totals[group]["pupil_responses"] += int(row["result"]["optical_response"])
            totals[group]["required_exposures"] += row["additional_exposures_required"]
            totals[group]["received_exposures"] += row["additional_exposures_received"]
            reasons[group][row["result"]["reason"]] += 1
    return {key: {"totals": dict(totals[key]), "reasons": dict(reasons[key])} for key in sorted(totals)}


def run(output, stage):
    seeds = SEEDS[stage]
    rows = [row for index, seed in enumerate(seeds) for row in trials(seed, index % len(BRIGHTNESS_ADU))]
    verify_pairs(rows)
    output.mkdir()
    protocol = {
        "dev_only": True,
        "runtime_eligible": False,
        "stage": stage,
        "layout_seeds": seeds,
        "shape": SHAPE,
        "sources": {
            path.name: sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__), Path(identity.__file__), Path(scenarios.__file__))
        },
        "analysis_scope": "Conditional candidate-level feasibility after an upstream accepted proposal",
        "exact_null": "All observed inputs identical to the matched star, optical ghost label only in scorer",
        "references": "Three externally identified disjoint star pupils; same camera exposures as target",
        "target_peak_adu_strata": BRIGHTNESS_ADU,
        "assumed_saturation_adu": SATURATION_ADU,
        "mask_sequence": identity.SEQUENCE,
        "open_in_A_sector_indices": identity.OPEN_SECTORS,
        "additional_frames": len(identity.SEQUENCE),
        "observation_exposure_s": EXPOSURE_S,
        "gain_setting": GAIN_SETTING,
        "observation_readout_s": READOUT_S,
        "lower_bound_extra_read_and_exposure_s": 4 * (EXPOSURE_S + READOUT_S),
        "coded_state_changes": 2,
        "commanded_tracking_or_focuser_moves": 0,
    }
    for name, data in (("protocol.json", protocol), ("summary.json", summarize(rows))):
        (output / name).write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    with (output / "rows.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stage", choices=SEEDS, required=True)
    args = parser.parse_args()
    run(args.output, args.stage)
