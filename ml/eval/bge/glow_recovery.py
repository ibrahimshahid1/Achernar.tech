"""Causal pointing choices and retained broad-pupil measurements on synthetic fields."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
import json

import numpy as np
from scipy import ndimage

from . import glow_calibration, glow_motion, glow_pairs, glow_pupils, glow_residual, glow_study
from . import metrics, profile_sweeps, pupil_edges, pupil_search, pupil_study, scenarios as sc


SEEDS = {"design": tuple(range(1828013501, 1828013505)), "validation": tuple(range(1828013801, 1828013813))}
SHAPE = glow_motion.SHAPE
EXPOSURE_S = 1.0
READOUT_S = 0.5


def _supported(mask, x, y, reach):
    if min(x + .5, y + .5, mask.shape[1] - .5 - x, mask.shape[0] - .5 - y) < reach:
        return False
    return not glow_pairs._covered(mask, x, y, reach)


def _partial_rim(image, invalid, noise, x, y, radius):
    """Fit only edge differences whose local samples are actually observed."""
    initial = x, y, radius
    c, s = glow_residual.C, glow_residual.S
    design = glow_residual.DIRECTION

    def sample(r):
        coordinates = y + r[:, None] * s, x + r[:, None] * c
        covered = ndimage.map_coordinates(invalid, coordinates, order=1, cval=1., prefilter=False) == 0
        pixels = ndimage.map_coordinates(image, coordinates, order=1, prefilter=False)
        return pixels, covered

    for scale, tolerance in ((.26, 2.8), (.15, 1.9)):
        half = max(5., radius * scale)
        grid = radius + np.arange(-half, half + .25, .5)
        pixels, covered = sample(grid)
        supported = ndimage.minimum_filter1d(covered, 9, axis=0)[4:-4]
        drop = (pixels[:-8] + pixels[1:-7] + pixels[2:-6] - pixels[6:-2] - pixels[7:-1] - pixels[8:]) / 3.
        peaks = np.where(supported, drop, -np.inf)
        valid = peaks.max(axis=0) >= 2.1 * noise
        edge = grid[4:-4][peaks.argmax(axis=0)]
        for cutoff in (max(3.5, tolerance), tolerance):
            if valid.sum() < 34 or np.min(valid.reshape(4, 16).sum(axis=1)) < 4:
                return None
            matrix = design[valid]
            if np.linalg.cond(matrix) > 2.5:
                return None
            fit = np.linalg.lstsq(matrix, edge[valid], rcond=None)[0]
            valid &= abs(edge - design @ fit) <= cutoff
        if valid.sum() < 34 or np.min(valid.reshape(4, 16).sum(axis=1)) < 4:
            return None
        radius, dx, dy = fit
        x, y = x + dx, y + dy
        if abs(radius / initial[2] - 1.) > .12 or np.hypot(x - initial[0], y - initial[1]) > 10.:
            return None
    pixels, covered = sample(radius * np.asarray([.12, .70, 1.15]))
    usable = covered.all(axis=0)
    if usable.sum() < 24:
        return None
    core, rim, collar = pixels[:, usable]
    if min(np.median(rim - core), np.median(rim - collar)) < 1.8 * noise:
        return None
    return float(x), float(y), float(radius), int(valid.sum())


def censored_rims(image, bad, primaries):
    """Provisional rims from the observed first frame, never focus measurements."""
    if not bad.any() or len(primaries) < 3:
        return [], 0
    noise = glow_pupils._scatter(np.asarray(image, dtype=np.float32), bad)
    if not np.isfinite(noise) or noise <= 0:
        return [], 0
    radius = float(np.median([p["r"] for p in primaries]))
    if sum(abs(p["r"] / radius - 1) <= .11 for p in primaries) < 3:
        return [], 0
    template = np.where(bad, 0., image - np.median(image[~bad])).astype(np.float32)
    invalid = bad.astype(np.float32)
    clipped = np.clip(template, -35 * noise, 45 * noise)
    seeds = pupil_edges._votes(clipped, bad, noise) + pupil_search._candidates(clipped, noise)
    candidates = []
    tested = 0
    for x, y, r in seeds:
        if abs(r / radius - 1.) > .24 or not glow_pairs._covered(bad, x, y, 1.18 * radius):
            continue
        if any(np.hypot(q["x"] - x, q["y"] - y) < .55 * radius for q in [*primaries, *candidates]):
            continue
        tested += 1
        fit = _partial_rim(template, invalid, noise, x, y, radius)
        if fit is None:
            continue
        x, y, r, sectors = fit
        if abs(r / radius - 1.) > .11 or not glow_pairs._covered(bad, x, y, 1.18 * r):
            continue
        if any(np.hypot(q["x"] - x, q["y"] - y) < .55 * radius for q in [*primaries, *candidates]):
            continue
        candidates.append(dict(x=x, y=y, r=r, sectors=sectors))
    return candidates, tested


def choose_direction(proposals, primaries, bad, choices, extra_radius):
    """Choose a side from prospective aperture clearance at equal displacement cost."""
    scores = {}
    for name, (dx, dy) in choices.items():
        def survives(p):
            return _supported(bad, p["x"] + dx, p["y"] + dy, 1.18 * (p["r"] + extra_radius) + 1.)

        scores[name] = dict(cleared=sum(survives(p) for p in proposals), retained=sum(survives(p) for p in primaries))
    side, values = max(scores.items(), key=lambda item: (item[1]["cleared"], item[1]["retained"]))
    return side if values["cleared"] > 0 else None, scores


def recover(first, second, bad, guess, radius_bound, proposals=None, *, measure_width):
    """Cross-identify visible candidates using motion and first-only mask evidence."""
    measured, fit = glow_motion.refine_translation(first, second, guess, radius_bound)
    gate = glow_pairs.confirm(first, second, bad, measured, measure_width=measure_width)
    if proposals is not None:
        allowed = []
        dx, dy = measured
        for i in gate["masked_hypotheses"]:
            q = second[i]
            if any(np.hypot(q["x"] - dx - p["x"], q["y"] - dy - p["y"]) <= 3.0
                   and abs(q["r"] / p["r"] - 1.) <= .15 for p in proposals):
                allowed.append(i)
        gate = dict(gate, masked_hypotheses=allowed)
    return gate, fit, measured


def _ids(frame, catalog):
    return {i: j for i, j, error, width in pupil_study.audit(frame, catalog)["width"] if error <= 1.5 and abs(width) <= .10}


def _truth_score(first, second, a, b, gate, *, keep, target, expected, alias):
    if second is None:
        values = set(_ids(first, a).values())
        misses = pupil_study.audit(first, a)["miss"]
        return dict(truth=len(first.sources), first_accurate=len(values), second_accurate=0,
                    total_accurate=len(values), total_added=0, total_lost=0, second_gain=0, second_loss=0,
                    total_extra=misses, first_extra=misses, second_extra=0,
                    target_truth=int(target < len(first.sources)), target_first=int(target in values), target_second=0,
                    target_total=int(target in values), target_restored=0, target_cleared=0, correct=0, wrong=0,
                    ambiguous=0, declined=0, skipped=1, valid_votes=0, wrong_votes=0, wrong_restored=0,
                    unmatched_first=0, unmatched_second=0)
    scores = glow_pairs._assess(first, second, a, b, gate, target, expected, alias)
    first_ids, second_ids = _ids(first, a), _ids(second, b)
    initial, final = set(first_ids.values()), set(second_ids.values())
    newly_admitted = {second_ids[i] for i in gate["masked_hypotheses"] if i in second_ids}
    total = initial | newly_admitted if keep else final
    new_extras = pupil_study.audit(second, [b[i] for i in gate["masked_hypotheses"]])["miss"]
    total_extra = scores["first_extra"] + new_extras if keep else scores["second_extra"]
    return dict(scores, total_accurate=len(total), total_added=len(total - initial), total_lost=len(initial - total),
                second_gain=len(final - initial), second_loss=len(initial - final), total_extra=total_extra,
                target_total=int(target in total), skipped=0, unmatched_first=gate["first_unmatched"],
                unmatched_second=gate["second_unmatched"])


def trials(seed):
    base = glow_motion._layout(seed)
    glow, source_dark, _ = glow_study.scene_glow(SHAPE, seed)
    group_dark = glow_study.stream_masters(source_dark, seed)
    clear = np.zeros(SHAPE, dtype=bool)
    pattern = glow_calibration.dark_pattern(*group_dark, clear)
    if pattern is None:
        raise RuntimeError("Independent synthetic darks disagree")
    rng = np.random.default_rng([seed, 34588])
    width_step = rng.uniform(3.7, 4.3) * (1 if seed % 4 in (0, 1) else -1)
    optical = rng.uniform(1.15, 1.65, 2)
    transmission = rng.uniform(.85, 1.06)
    dx, dy = rng.uniform(42., 46.), rng.uniform(-6., 6.)
    casts = {"left": (-dx, dy), "right": (dx, dy)}
    actual = {side: np.asarray(vector) + rng.uniform(-.25, .25, 2) for side, vector in casts.items()}
    guess = {}
    for side, real in actual.items():
        theta = rng.uniform(0, 2*np.pi)
        guess[side] = real + rng.uniform(1.45, 2.25) * np.array([np.cos(theta), np.sin(theta)])
    background = np.asarray(1000. + glow, dtype=np.float32)
    noise = [glow_study.read_draw(seed, draw, SHAPE) for draw in range(2)]

    # Truth only constructs the stress layout and scores results later. None of
    # this information enters censored_rims, choose_direction or recover.
    target = int(np.argmax([glow[round(q.y), round(q.x)] for q in base.sources]))
    q = base.sources[target]
    x, y = round(q.x), round(q.y)
    orientation = "right" if seed % 2 else "left"
    strip = clear.copy()
    left, right = (x + 17, x + 30) if orientation == "right" else (x - 29, x - 16)
    strip[y - 50:y + 50, left:right] = True
    cases = (("strip", "pointing"), ("strip", "focus_pointing"), ("unmasked", "focus_pointing"),
             ("resizing_fixed_shells", "focus_pointing"), ("masked_blank", "focus_pointing"),
             ("paired_alias", "focus_pointing"))
    cache, identity = {}, {}

    def frame(draw, mask, dither, width, present):
        key = draw, bool(mask.any()), tuple(dither), width, present
        if key not in cache:
            observation = glow_pairs._render(base, dither, width, optical[draw], 1. if draw == 0 else transmission,
                                             background, mask, noise[draw], present)
            cache[key] = observation, glow_motion._catalogs(observation, pattern)
        return cache[key]

    for scene, mode in cases:
        alias = scene == "paired_alias"
        shell = scene == "resizing_fixed_shells"
        present = scene != "masked_blank"
        mask = clear if scene == "unmasked" else strip
        focus = mode == "focus_pointing"
        first, (_, primaries, bad, fitted) = frame(0, mask, (0., 0.), 0., present)
        planned_fit = bool(bad.any() and len(primaries) >= 3)
        estimate = glow_calibration.fit_level(first.image, bad, pattern)[0] if planned_fit else None
        proposals, checked = censored_rims(first.image - estimate, bad, primaries) if estimate is not None else ([], 0)
        choice, predicted = choose_direction(proposals, primaries, bad, casts, extra_radius=4.3 if focus else 0.)
        expected = 0 if not present or shell or alias else int(np.sign(width_step)) if focus else 1
        first_truth = replace(first, sources=[]) if shell or alias else first
        observed = {}
        for side, vector in casts.items():
            second, (_, catalog, _, _) = frame(1, mask, (0., 0.) if shell else actual[side], width_step if focus else 0., present)
            second_truth = replace(second, sources=[]) if shell or alias else second
            old = recover(primaries, catalog, bad, guess[side], 2.5, measure_width=focus)
            strict = recover(primaries, catalog, bad, guess[side], 2.5, proposals, measure_width=focus) if side == choice else None
            observed[side] = dict(second=second, truth=second_truth, catalog=catalog, old=old, strict=strict,
                                  motion=float(np.hypot(*vector)))

        def outcome(side, *, keep, adaptive):
            if side is None:
                score = _truth_score(first_truth, None, primaries, [], None, keep=True, target=target, expected=expected, alias=alias)
                return dict(score=score, decision=None, side=None, inputs=[first.input_hashes()], added_exposures=0,
                            exposure_readout_s=EXPOSURE_S+READOUT_S, command_motion_px=0., detections=1,
                            planning_rim_fits=checked if adaptive else 0, planning_sky_fits=int(adaptive and planned_fit))
            second = observed[side]
            gate, fit, translation = second["strict"] if adaptive else second["old"]
            score = _truth_score(first_truth, second["truth"], primaries, second["catalog"], gate, keep=keep,
                                 target=target, expected=expected, alias=alias)
            return dict(score=score, decision=gate, refinement=fit, translation_xy=translation, side=side,
                        inputs=[first.input_hashes(), second["second"].input_hashes()], added_exposures=1,
                        exposure_readout_s=2*(EXPOSURE_S+READOUT_S), command_motion_px=second["motion"], detections=2,
                        planning_rim_fits=checked if adaptive else 0, planning_sky_fits=int(adaptive and planned_fit))

        arms = {side + "_second": outcome(side, keep=False, adaptive=False) for side in casts}
        arms.update({side + "_retained": outcome(side, keep=True, adaptive=False) for side in casts})
        arms["adaptive_retained"] = outcome(choice, keep=True, adaptive=True)
        shared = {m: (arm["side"], arm["inputs"], arm["decision"]) for m, arm in arms.items()}
        if scene == "strip":
            identity[mode] = shared
        if alias and shared != identity[mode]:
            raise RuntimeError("Paired alias changed an observable input, motion choice or decision")
        yield dict(layout=seed, cohort=scene, mode=mode, mask_side=orientation, arms=arms, plans=predicted,
                   proposals=proposals, first_sky_fit=fitted, dark_inputs=[sc.sha256_array(m) for m in group_dark])


def summary(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[f"{r['cohort']}/{r['mode']}"].append(r)
        if r["cohort"] == "strip":
            groups[f"{r['cohort']}/{r['mode']}/{r['mask_side']}"].append(r)
    out = {}
    for label, cases in sorted(groups.items()):
        arms = {}
        for name in cases[0]["arms"]:
            total, commands = Counter(), Counter()
            for row in cases:
                a = row["arms"][name]
                total.update(a["score"])
                total.update({k: a[k] for k in ("added_exposures", "exposure_readout_s", "command_motion_px",
                                                 "detections", "planning_rim_fits", "planning_sky_fits")})
                commands[a["side"] or "no_second"] += 1
            arms[name] = dict(total, directions=dict(commands))
        out[label] = dict(layouts=len(cases), arms=arms)
    return out


def run(out, stage):
    out.mkdir(parents=True, exist_ok=False)
    modules = (glow_calibration, glow_motion, glow_pairs, glow_pupils, glow_residual, glow_study, metrics, profile_sweeps,
               pupil_edges, pupil_search, pupil_study, sc)
    paths = [Path(__file__), *(Path(m.__file__) for m in modules)]

    def hashes():
        return {p.name: profile_sweeps.sha(p) for p in paths}

    protocol = dict(dev_only=True, runtime_eligible=False, stage=stage, seeds=SEEDS[stage], sources=hashes(),
                    exposure_s=EXPOSURE_S, readout_s=READOUT_S, motion_overhead_s=None, shape=SHAPE)
    profile_sweeps.dump(out / "protocol.json", protocol)
    rows = []
    with (out / "rows.jsonl").open("x") as stream:
        for seed in SEEDS[stage]:
            for row in trials(seed):
                rows.append(row)
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            print(f"recovery layout {seed} complete", flush=True)
    if protocol["sources"] != hashes():
        raise RuntimeError("Algorithm changed during the experiment")
    profile_sweeps.dump(out / "summary.json", dict(cohorts=summary(rows), rows=profile_sweeps.sha(out / "rows.jsonl"),
                                                    protocol=profile_sweeps.sha(out / "protocol.json")))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--stage", choices=tuple(SEEDS), default="design")
    args = parser.parse_args()
    run(args.out, args.stage)


if __name__ == "__main__":
    main()
