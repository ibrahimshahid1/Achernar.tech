"""Separate repeatable width error from exposure noise on matched development tracks."""

import json
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path

import numpy as np

from . import companion_direction as direction
from . import companion_direction_study as prior
from . import companion_dither_study as dither
from . import companion_study as layouts
from . import companion_width as width
from . import companions
from . import empirical_pupils as peer
from . import empirical_study as scoring
from . import profile_sweeps as io
from . import python_methods as pm
from . import scenarios as sc

SEED = 1726479501
DESIGN = tuple((radius, ratio) for radius, ratio in product((18, 26, 34), (0.06, 0.12))) + (
    (26, 0.06),
    (34, 0.12),
)
STEPS = (-0.64, -0.34, -0.28, -0.23, 0.0, 0.23, 0.28, 0.34, 0.64)
ARMS = ("uncorrected", "separate", "recentered")
REPEATS = 3
GAIN = 1.65
PEDESTAL = 900.0
READ_NOISE = 8.0
REPEAT_LINK_PX = 1.35
NEAR_BOUNDARY_PX = 0.05


def templates(first, shift, step, index, epoch):
    stars = [
        (s.x + shift[0], s.y + shift[1], s.flux, dict(s.psf, r_out_px=s.psf["r_out_px"] + step))
        for s in first.sources
    ]
    return tuple(
        sc._v2_frame(
            f"dev-repeat-{index}-{epoch}-{kind}",
            "Companion repeat development",
            SEED,
            index * 2 + epoch,
            sc.SPLIT_DEV,
            "dev_companion_repeat",
            seq,
            {},
            first.width,
            first.height,
            sky=first.background,
        )
        for kind, seq in (("blend", stars), ("isolated", stars[::2]))
    )


def exposure_pair_views(frames, index, draw, epoch):
    """Use new photon and read realizations at each epoch and repeat."""
    blend, isolated = frames
    shot_rng, companion_rng = [
        np.random.default_rng(s) for s in np.random.SeedSequence([SEED, index, draw, epoch, 80917]).spawn(2)
    ]
    sky = isolated.background - PEDESTAL
    primary = isolated.source_image.astype(float)
    extra = np.maximum(0.0, blend.source_image.astype(float) - primary)
    raw, primary_std, sky_std = sc.poisson_read(shot_rng, PEDESTAL, sky, primary, GAIN, READ_NOISE)
    companion = companion_rng.poisson(extra * GAIN) / GAIN
    total_std = np.sqrt(primary_std**2 + extra / GAIN)
    return tuple(
        replace(
            frame,
            image=data.astype(np.float32),
            noise_std=std,
            noise_std_sky=sky_std,
            metadata=dict(frame.metadata, noise_model="poisson_read", repeat=draw),
        )
        for frame, data, std in ((blend, raw + companion, total_std), (isolated, raw, primary_std))
    )


def measure(frame):
    return peer.measure(
        companions.Exposure.measure(frame.image, pm.variant_unusable_mask(frame.image, frame.masks))
    )


def measurements(stations, motion):
    records = width.trial(stations, motion)
    estimates = []
    for record in records:
        measured, route = prior._widths(stations, record)
        shifts = {
            arm: None if None in measured[arm] else measured[arm][1].hfr - measured[arm][0].hfr
            for arm in ARMS
        }
        xy = [(a["x"], a["y"]) for a in record["anchors"]]
        estimates.append({"xy": xy, "shifts": shifts, "route": route})
    return estimates


def links(first, repeat):
    """Require a unique geometric counterpart at both measured endpoints."""
    a = np.asarray([p["xy"] for p in first]).reshape(-1, 2, 2)
    b = np.asarray([p["xy"] for p in repeat]).reshape(-1, 2, 2)
    near = (np.linalg.norm(a[:, None] - b[None], axis=-1) <= REPEAT_LINK_PX).all(axis=-1)
    unique = near & (near.sum(0) == 1) & (near.sum(1)[:, None] == 1)
    return dict(zip(*unique.nonzero(), strict=True))


def usable(item):
    return all(x is not None for x in item["shifts"].values())


def decisions(observations):
    """Build all decisions from measured tracks before reading the simulator truth."""
    first = observations[0]
    maps = [links(first, repeat) for repeat in observations[1:]]
    first_only = [(i,) for i, track in enumerate(first) if usable(track)]
    common = [
        (i, *(m[i] for m in maps))
        for (i,) in first_only
        if all(i in m and usable(observations[j][m[i]]) for j, m in enumerate(maps, 1))
    ]
    arms = {}
    for arm in ARMS:
        series = [
            [obs[i]["shifts"][arm] for obs, i in zip(observations, track, strict=True)] for track in common
        ]
        repeats = np.asarray(series, dtype=float).reshape(-1, REPEATS).T
        tracks = [first[i]["shifts"][arm] for (i,) in first_only]
        repeated = repeats.mean(axis=0)
        arms[arm] = {
            "first_native": direction.decide(tracks, direction.PRACTICAL),
            "first_matched": direction.decide(repeats[0], direction.PRACTICAL),
            "three_pairs": direction.decide(repeated, direction.PRACTICAL),
            "repeat_medians": np.median(repeats, axis=1).tolist() if len(common) >= 3 else None,
        }
    return first_only, common, arms


def audit(frames, observations, kind, step):
    native, common, actions = decisions(observations)
    primaries = (
        list(range(len(frames[0][0].sources)))
        if kind == "isolated"
        else list(range(0, len(frames[0][0].sources), 2))
    )
    truth_shift = [
        frames[0][1].sources[i].hfr_true_px - frames[0][0].sources[i].hfr_true_px for i in primaries
    ]
    truth = float(np.median(truth_shift))
    threshold_distance = abs(truth) - direction.PRACTICAL.deadband_px
    if step == 0:
        band = "stationary"
    elif threshold_distance < -NEAR_BOUNDARY_PX:
        band = "inside_far"
    elif threshold_distance < 0:
        band = "inside_near"
    elif threshold_distance < NEAR_BOUNDARY_PX:
        band = "outside_near"
    else:
        band = "outside_far"
    verified = []
    for pair, records in zip(frames, observations, strict=True):
        a, b = [
            scoring._truth_matches([{"x": r["xy"][i][0], "y": r["xy"][i][1]} for r in records], f)
            for i, f in enumerate(pair)
        ]
        verified.append({i: a[i] for i in a if a[i] == b.get(i) and a[i] in primaries})

    def score(action, track_ids):
        decision, estimate, support = action
        good = all(
            verified[0].get(track_ids[k][0]) is not None
            and all(verified[j].get(i) == verified[0][track_ids[k][0]] for j, i in enumerate(track_ids[k]))
            for k in support
        )
        result = direction.score(
            decision, good, direction.sign(truth, direction.PRACTICAL.deadband_px), step == 0
        )
        return {
            "decision": decision,
            "estimate": estimate,
            "outcome": result,
            "support": len(support),
            "verified": good,
        }

    return {
        "truth_hfr_change": truth,
        "near_band": band,
        "signed_threshold_distance_px": threshold_distance,
        "truth_direction": direction.sign(truth, direction.PRACTICAL.deadband_px),
        "native_tracks": len(native),
        "common_tracks": len(common),
        "arms": {
            arm: {
                "first_native": score(q["first_native"], native),
                "first_matched": score(q["first_matched"], [t[:1] for t in common]),
                "three_pairs": score(q["three_pairs"], common),
                "repeat_medians": q["repeat_medians"],
            }
            for arm, q in actions.items()
        },
    }


def trial(task):
    index, (radius, ratio) = task
    spacing = 0.65 if index % 2 == 0 else 1.0
    field = next(layouts.images(SEED, index, radius, ratio, spacing, varied=True))
    shift = dither._vector(index)
    motion = dither.method.Dither(*shift)
    first_templates = templates(field, (0.0, 0.0), 0.0, index, 0)
    first_frames = [exposure_pair_views(first_templates, index, draw, 0) for draw in range(REPEATS)]
    first_stations = [tuple(measure(f) for f in views) for views in first_frames]
    rows = []
    for step in STEPS:
        second_templates = templates(field, shift, step, index, 1)
        second_frames = [exposure_pair_views(second_templates, index, draw, 1) for draw in range(REPEATS)]
        for view, kind in enumerate(("blend", "isolated")):
            frames = [(a[view], b[view]) for a, b in zip(first_frames, second_frames, strict=True)]
            results = [
                measurements((a[view], measure(b[view])), motion)
                for a, b in zip(first_stations, second_frames, strict=True)
            ]
            fingerprints = [[f.input_hashes() for f in pair] for pair in frames]
            for epoch in range(2):
                if len({pair[epoch]["image"] for pair in fingerprints}) != REPEATS:
                    raise RuntimeError("Exposure repeats share identical noisy pixels")
            rows.append(
                dict(
                    index=index,
                    radius=radius,
                    ratio=ratio,
                    spacing=spacing,
                    step=step,
                    kind=kind,
                    inputs=fingerprints,
                    measurements=results,
                    **audit(frames, results, kind, step),
                )
            )
    return rows


def decomposition(repeat_errors):
    """Estimate within-case variance and repeatable squared error separately."""
    errors = np.asarray(repeat_errors, dtype=float)
    if not len(errors):
        return None
    within = float(np.mean(np.var(errors, axis=1, ddof=1)))
    average = errors.mean(axis=1)
    repeatable = float(np.mean(average**2) - within / errors.shape[1])
    mse = float(np.mean(errors**2))
    return {
        "cases": len(errors),
        "within_variance_px2": within,
        "repeatable_mse_px2": repeatable,
        "pooled_one_pair_mse_px2": mse,
        "estimated_noise_fraction": within / mse if mse else None,
        "signed_mean_bias_px": float(average.mean()),
    }


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        label = f"{row['kind']}/{row['near_band']}"
        groups[row["kind"]].append(row)
        groups[label].append(row)
        groups[f"{label}/{row['truth_direction']}"].append(row)
    result = {}
    for group, fields in sorted(groups.items()):
        arms = {}
        for arm in ARMS:
            modes = ("first_native", "first_matched", "three_pairs")
            outcomes = {
                key: dict(Counter(row["arms"][arm][key]["outcome"] for row in fields)) for key in modes
            }
            estimates = {}
            for mode in modes:
                errors = [
                    row["arms"][arm][mode]["estimate"] - row["truth_hfr_change"]
                    for row in fields
                    if row["arms"][arm][mode]["estimate"] is not None
                ]
                estimates[mode] = {
                    "n": len(errors),
                    "mae": float(np.mean(np.abs(errors))) if errors else None,
                    "mean": float(np.mean(errors)) if errors else None,
                }
            repeat_errors = [
                np.asarray(row["arms"][arm]["repeat_medians"]) - row["truth_hfr_change"]
                for row in fields
                if row["arms"][arm]["repeat_medians"] is not None
            ]
            transitions = Counter(
                (row["arms"][arm]["first_matched"]["outcome"], row["arms"][arm]["three_pairs"]["outcome"])
                for row in fields
            )
            arms[arm] = {
                "outcomes": outcomes,
                "estimate_error": estimates,
                "decomposition": decomposition(repeat_errors),
                "transitions": {"/".join(k): v for k, v in sorted(transitions.items())},
            }
        result[group] = {
            "fields": len(fields),
            "layouts": len({x["index"] for x in fields}),
            "arms": arms,
            "native_tracks": sum(x["native_tracks"] for x in fields),
            "common_tracks": sum(x["common_tracks"] for x in fields),
        }
    return result


def run(output, workers):
    output.mkdir(parents=True, exist_ok=False)
    hashes = layouts._sources()
    io.dump(
        output / "protocol.json",
        {
            "development_only": True,
            "runtime_eligible": False,
            "seed": SEED,
            "design": DESIGN,
            "steps": STEPS,
            "repeats": REPEATS,
            "measured_track_match_px": REPEAT_LINK_PX,
            "boundary_half_band_px": NEAR_BOUNDARY_PX,
            "gain_e_per_adu": GAIN,
            "read_noise_e": READ_NOISE,
            "pedestal_adu": PEDESTAL,
            "rules": asdict(direction.PRACTICAL),
            "sources": hashes,
            "dependence": "same layout and optical configuration for all repeats and counterfactuals; noise independent across repeats and stations",
            "decision": "arithmetic mean of three changes per measured common track, then identical field decision",
        },
    )
    rows = []
    tasks = list(enumerate(DESIGN, start=301))
    with ProcessPoolExecutor(max_workers=workers) as pool, (output / "cases.jsonl").open("x") as stream:
        for result in pool.map(trial, tasks):
            for row in result:
                print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=stream)
            rows.extend(result)
            stream.flush()
            print(f"Completed layout {result[0]['index']}", flush=True)
    if hashes != layouts._sources():
        raise RuntimeError("Measurement source changed during the run")
    io.dump(output / "summary.json", summarize(rows))
    io.dump(
        output / "hashes.json",
        {k: io.sha(output / k) for k in ("protocol.json", "cases.jsonl", "summary.json")},
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    run(**vars(parser.parse_args()))
