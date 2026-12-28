"""Development-only pupil confirmation with a second focus or pointing observation."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
import json

import numpy as np

from . import glow_calibration, glow_pupils, glow_study, metrics, profile_sweeps, pupil_search, pupil_study
from . import python_methods as pm, scenarios as sc, smooth_sky


SEEDS = {"design": tuple(range(1828011601, 1828011604)), "validation": tuple(range(1828011801, 1828011813))}
SHAPE = (520, 760)
ARMS = ("raw", "raw_peers", "calibrated_peers")
MODES = ("repeat", "focus", "dither", "focus_dither")


def _xy(items):
    return [(p["x"], p["y"]) for p in items]


def _covered(mask, x, y, radius):
    xi, yi = round(x), round(y)
    reach = int(np.ceil(radius)) + 1
    if min(xi, yi, mask.shape[1] - 1 - xi, mask.shape[0] - 1 - yi) < reach:
        return False
    cut = np.s_[yi - reach:yi + reach + 1, xi - reach:xi + reach + 1]
    yy, xx = np.mgrid[cut]
    return bool(np.any(mask[cut] & ((xx - x) ** 2 + (yy - y) ** 2 <= radius**2)))


def confirm(first, second, mask, dither, *, measure_width):
    """Associate in a known detector translation and retain per-pair votes."""
    dx, dy = dither
    registered = [dict(p, x=p["x"] - dx, y=p["y"] - dy) for p in second]
    links = metrics.match_greedy(_xy(first), _xy(registered), [3.0] * len(second))
    if measure_width:
        change = pupil_search.change(first, registered)
        shift = change["shift_px"]
        votes = [(i, j) for i, j, _ in links if shift is not None
                 and abs(second[j]["hfr_px"] - first[i]["hfr_px"] - shift) <= .75]
        accepted = shift is not None
        reason = change["reason"]
    else:
        shift = None
        votes = [(i, j) for i, j, _ in links if abs(second[j]["hfr_px"] - first[i]["hfr_px"]) <= .75]
        accepted = len(votes) >= 3 and 4 * len(votes) >= 3 * len(links)
        reason = None if accepted else "insufficient_stationary_width_matches"
    unpaired = set(range(len(second))) - {j for _, j, _ in links}
    rescued = []
    if accepted and (dx != 0.0 or dy != 0.0):
        radii = np.array([second[j]["r"] for _, j in votes])
        reference = float(np.median(radii))
        signed_radius_change = float(np.median([second[j]["r"] - first[i]["r"] for i, j in votes]))
        for j in sorted(unpaired):
            old = registered[j]
            present = second[j]
            previous_radius = present["r"] - signed_radius_change
            if abs(present["r"] / reference - 1) < .10 and previous_radius > 0 and _covered(
                    mask, old["x"], old["y"], 1.2 * previous_radius):
                rescued.append(j)
    return dict(accepted=accepted, reason=reason, width_shift_px=shift, links=links, votes=votes,
                masked_hypotheses=rescued, first_unmatched=len(first) - len(links),
                second_unmatched=len(second) - len(links), exposures=2, added_exposures=1)


def _catalogs(frame, pattern):
    bad = pm.variant_unusable_mask(frame.image, frame.masks)
    level, _, report = glow_calibration.fit_level(frame.image, bad, pattern)
    adjusted = frame.image if level is None else np.where(bad, frame.image, frame.image - level)
    raw, _ = pupil_search.detect(frame.image, bad)
    raw_peers, _ = glow_pupils.recover(frame.image, bad, raw)
    calibrated, _ = pupil_search.detect(adjusted, bad)
    calibrated_peers, _ = glow_pupils.recover(adjusted, bad, calibrated)
    return {"raw": raw, "raw_peers": raw_peers,
            "calibrated_peers": glow_pupils.supplement(raw, calibrated_peers)}, bad, report


def _render(base, dither, radius_change, seeing, flux_scale, sky, mask, noise, present):
    if present:
        stars = []
        for q in base.sources:
            profile = dict(q.psf, r_out_px=q.psf["r_out_px"] + radius_change, sigma_seeing_px=seeing)
            stars.append((q.x + dither[0], q.y + dither[1], q.flux * flux_scale, profile))
        signal, truth = sc.add_stars(sky.shape, stars)
        sc.assign_blend_groups(truth, 10.0)
    else:
        truth = []
        signal = np.zeros(sky.shape, dtype=np.float32)
    frame = replace(base, source_image=signal, sources=truth)
    return glow_study.observe(frame, sky, noise, mask=mask, photon=True)


def _assess(first, second, a, b, decision, target, expected, alias):
    def owners(frame, items):
        return {i: (j, error) for i, j, distance, error in pupil_study.audit(frame, items)["width"] if distance <= 1.5}

    fa, fb = owners(first, a), owners(second, b)
    accurate = [{j for j, e in x.values() if abs(e) <= .10} for x in (fa, fb)]
    width = decision["width_shift_px"]
    valid_votes = 0
    for i, j in decision["votes"]:
        correct_width = width is None or (b[j]["hfr_px"] - a[i]["hfr_px"]) * expected > 0
        if correct_width and i in fa and j in fb and fa[i][0] == fb[j][0] and max(abs(fa[i][1]), abs(fb[j][1])) <= .10:
            valid_votes += 1
    restored = {fb[j][0] for j in decision["masked_hypotheses"] if j in fb and abs(fb[j][1]) <= .10} - accurate[0]
    true_count = len(first.sources)
    covered = []
    for frame in (first, second):
        if target < len(frame.sources):
            pupil = frame.sources[target]
            covered.append(_covered(frame.combined_mask(), pupil.x, pupil.y, 1.2 * pupil.psf["r_out_px"]))
    valid_result = decision["accepted"] and expected != 0 and valid_votes >= 3 and (
        width is None or width * expected > 0)
    return dict(truth=true_count, first_accurate=len(accurate[0]), second_accurate=len(accurate[1]),
                both_accurate=len(accurate[0] & accurate[1]), new_accurate=len(accurate[1] - accurate[0]),
                first_extra=len(a) - len(fa), second_extra=len(b) - len(fb),
                valid_votes=valid_votes, wrong_votes=len(decision["votes"]) - valid_votes,
                restored=len(restored), wrong_restored=len(decision["masked_hypotheses"]) - len(restored),
                target_truth=int(target < true_count), target_first=int(target in accurate[0]),
                target_second=int(target in accurate[1]), target_restored=int(target in restored),
                target_cleared=int(covered == [True, False]),
                correct=int(valid_result), wrong=int(decision["accepted"] and not valid_result and not alias),
                ambiguous=int(alias and decision["accepted"]), declined=int(not decision["accepted"]))


def trials(seed):
    base = glow_study.pupils(seed, SHAPE)
    glow, shifted_dark, _ = glow_study.scene_glow(SHAPE, seed)
    masters = glow_study.stream_masters(shifted_dark, seed)
    empty = np.zeros(SHAPE, dtype=bool)
    pattern = glow_calibration.dark_pattern(*masters, empty)
    if pattern is None:
        raise ValueError("Synthetic split darks disagree")
    noise = [glow_study.read_draw(seed, i, SHAPE) for i in (0, 1)]
    rng = np.random.default_rng([seed, 639])
    command = np.array([-rng.uniform(41, 45), rng.uniform(-7, 7)])
    landing = command + rng.uniform(-.25, .25, 2)
    seeing = rng.uniform(1.15, 1.65, 2)
    transmission = rng.uniform(.78, 1.05)
    width_change = rng.uniform(3.8, 4.4) * (1 if seed % 2 else -1)
    background = np.asarray(1000.0 + glow, dtype=np.float32)
    target = int(np.argmax([glow[round(q.y), round(q.x)] for q in base.sources]))
    t = base.sources[target]
    cx, cy = round(t.x), round(t.y)
    defect = empty.copy()
    defect[cy - 45:cy + 45, cx + 17:cx + 25] = True
    first_cache, second_cache = {}, {}
    groups = ("unmasked", "masked", "fixed_shells", "resizing_fixed_shells", "blank", "masked_blank", "paired_alias")
    for group in groups:
        alias = group == "paired_alias"
        is_shell = group in ("fixed_shells", "resizing_fixed_shells")
        present = group not in ("blank", "masked_blank")
        mask = defect if group in ("masked", "masked_blank", "paired_alias") else empty
        cache_key = present, bool(mask.any())
        if cache_key not in first_cache:
            first = _render(base, (0., 0.), 0., seeing[0], 1., background, mask, noise[0], present)
            first_cache[cache_key] = first, _catalogs(first, pattern)
        first, (initial, bad, fit_first) = first_cache[cache_key]
        for mode in MODES:
            dither = "dither" in mode
            focus = "focus" in mode
            observed_dither = landing if dither and not is_shell else (0., 0.)
            size_change = width_change if focus and group != "fixed_shells" else 0.
            second_key = cache_key, tuple(observed_dither), float(size_change)
            if second_key not in second_cache:
                second = _render(base, observed_dither, size_change, seeing[1], transmission, background, mask, noise[1], present)
                second_cache[second_key] = second, _catalogs(second, pattern)
            second, (final, _, fit_second) = second_cache[second_key]
            truth_first = replace(first, sources=[]) if is_shell or alias else first
            truth_second = replace(second, sources=[]) if is_shell or alias else second
            signal_expected = present and not is_shell and not alias
            expected = (int(np.sign(width_change)) if focus else int(dither)) if signal_expected else 0
            arms = {}
            for arm in ARMS:
                result = confirm(initial[arm], final[arm], bad, command if dither else (0., 0.),
                                 measure_width=focus or mode == "repeat")
                score = _assess(truth_first, truth_second, initial[arm], final[arm], result, target, expected, alias)
                arms[arm] = dict(decision=result, score=score)
            yield dict(seed=seed, group=group, mode=mode, arms=arms, expected=expected,
                       origin="unidentifiable_by_image_pair" if alias else group,
                       inputs=[first.input_hashes(), second.input_hashes()], diagnostics=[fit_first, fit_second],
                       dark_inputs=[sc.sha256_array(m) for m in masters], width_change_px=float(width_change),
                       commanded_dither_xy=list(command) if dither else [0., 0.])


def run(out, stage):
    out.mkdir(parents=True, exist_ok=False)
    modules = (glow_calibration, glow_pupils, glow_study, metrics, profile_sweeps, pupil_search, pupil_study, pm, sc, smooth_sky)
    paths = [Path(__file__), *(Path(m.__file__) for m in modules)]

    def sources():
        return {p.name: profile_sweeps.sha(p) for p in paths}

    protocol = dict(seeds=SEEDS[stage], modes=MODES, sources=sources(), stage=stage, dev_only=True,
                    runtime_eligible=False, single_exposures=1, paired_exposures=2, shape=SHAPE)
    rows_path = out / "rows.jsonl"
    profile_sweeps.dump(out / "protocol.json", protocol)
    totals = defaultdict(lambda: {m: Counter() for m in ARMS})
    with rows_path.open("x") as stream:
        for seed in SEEDS[stage]:
            identities = {}
            for r in trials(seed):
                g, mode = r["group"], r["mode"]
                if g == "masked":
                    identities[mode] = r
                if g == "paired_alias":
                    baseline = identities[mode]
                    if r["inputs"] != baseline["inputs"] or any(
                        r["arms"][m]["decision"] != baseline["arms"][m]["decision"] for m in ARMS
                    ):
                        raise ValueError("A pixel-identical paired control changed the measured decisions")
                for m in ARMS:
                    arm = r["arms"][m]
                    totals[f"{g}/{mode}"][m].update(dict(arm["score"], fields=1,
                        **{k: arm["decision"][k] for k in ("first_unmatched", "second_unmatched", "exposures", "added_exposures")}))
                print(json.dumps(r, allow_nan=False), file=stream, flush=True)
            print(f"pair layout {seed} complete", flush=True)
    if sources() != protocol["sources"]:
        raise RuntimeError("Source changed during the experiment")
    profile_sweeps.dump(out / "summary.json", dict(cohorts=totals, stage=stage, rows=profile_sweeps.sha(rows_path),
                                                    protocol=profile_sweeps.sha(out / "protocol.json")))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--stage", choices=tuple(SEEDS), default="design")
    args = parser.parse_args()
    run(args.out, args.stage)


if __name__ == "__main__":
    main()
