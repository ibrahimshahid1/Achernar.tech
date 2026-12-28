"""Broad-pupil motion confirmation with measured pointing uncertainty."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
import json

import numpy as np

from . import glow_calibration, glow_pairs, glow_pupils, glow_residual, glow_study
from . import metrics, profile_sweeps, pupil_edges, pupil_search, pupil_study
from . import python_methods as pm, scenarios as sc, smooth_sky


SEEDS = {"design": tuple(range(1828013001, 1828013004)), "validation": tuple(range(1828013201, 1828013213))}
SHAPE = (520, 760)
UNCERTAINTY = {"precise": (.15, .40, .60), "imperfect": (1.4, 2.4, 2.5), "degraded": (3.3, 4.2, 4.5)}


def refine_translation(first, second, estimate, bound):
    """Refine an independently supplied dither with agreeing measured rim centers."""
    motion = np.asarray(estimate, dtype=float)
    if motion.shape != (2,) or not np.isfinite(motion).all() or not np.isfinite(bound) or not 0 <= bound <= 4.5:
        raise ValueError("Expected a finite pointing estimate and bounded uncertainty")
    if bound == 0 or np.linalg.norm(motion) <= 2 * bound:
        return tuple(motion), {"reason": "no_useful_pointing_prior", "votes": 0}
    a = glow_pairs._xy(first)
    b = glow_pairs._xy(second)
    shifted = [tuple(np.asarray(p) - motion) for p in b]
    links = metrics.match_greedy(a, shifted, [bound + 1.0] * len(b))
    if len(links) < 3:
        return tuple(motion), {"reason": "insufficient_matches", "votes": 0}
    offsets = np.array([np.asarray(b[j]) - a[i] for i, j, _ in links])
    median = np.median(offsets, axis=0)
    okay = np.linalg.norm(offsets - median, axis=1) <= .75
    votes = int(np.count_nonzero(okay))
    if votes < 3 or 4 * votes < 3 * len(links):
        return tuple(motion), {"reason": "incoherent_motion", "votes": votes}
    fitted = np.median(offsets[okay], axis=0)
    if np.linalg.norm(fitted - motion) > bound:
        return tuple(motion), {"reason": "outside_pointing_bound", "votes": votes}
    return tuple(fitted), {"reason": "refined", "votes": votes}


def _catalogs(frame, pattern):
    bad = pm.variant_unusable_mask(frame.image, frame.masks)
    level, _, report = glow_calibration.fit_level(frame.image, bad, pattern)
    raw, _ = pupil_search.detect(frame.image, bad)
    if level is None:
        raw_peers, _ = glow_pupils.recover(frame.image, bad, raw)
        return raw_peers, raw_peers, bad, report
    image = frame.image - level
    calibrated, _ = pupil_search.detect(image, bad)
    peers, _ = glow_pupils.recover(image, bad, calibrated)
    frozen = glow_pupils.supplement(raw, peers)
    _, proposed, photometry = glow_residual.measure(image, bad, frozen)
    broad = glow_pupils.supplement(photometry, proposed)
    return frozen, broad, bad, report


def _layout(seed):
    template = glow_study.pupils(seed, SHAPE)
    rng = np.random.default_rng([seed, 114])
    r40 = rng.uniform(38.5, 41.5)
    sources = [replace(q, psf=dict(q.psf, r_out_px=r40 * rng.uniform(.96, 1.04))) for q in template.sources]
    return replace(template, sources=sources)


def trials(seed):
    base = _layout(seed)
    glow, reference, _ = glow_study.scene_glow(SHAPE, seed)
    masters = glow_study.stream_masters(reference, seed)
    empty = np.zeros(SHAPE, dtype=bool)
    pattern = glow_calibration.dark_pattern(*masters, empty)
    if pattern is None:
        raise RuntimeError("Split synthetic darks disagree")
    rng = np.random.default_rng([seed, 34208])
    command = np.array((-rng.uniform(42, 46), rng.uniform(-7.5, 7.5)))
    actual = command + rng.uniform(-.25, .25, 2)
    optics = rng.uniform(1.15, 1.65, 2)
    first_light, second_light = 1., rng.uniform(.83, 1.08)
    step = rng.uniform(3.7, 4.3) * (1 if seed % 2 else -1)
    background = np.asarray(1000. + glow, dtype=np.float32)
    noise = [glow_study.read_draw(seed, draw, SHAPE) for draw in range(2)]
    target = int(np.argmax([glow[round(q.y), round(q.x)] for q in base.sources]))
    q = base.sources[target]
    x, y = round(q.x), round(q.y)
    strip = empty.copy()
    strip[y - 51:y + 49, x + 17:x + 30] = True
    priors = {}
    for label, (low, high, bound) in UNCERTAINTY.items():
        angle = rng.uniform(0, 2 * np.pi)
        vector = actual + rng.uniform(low, high) * np.array([np.cos(angle), np.sin(angle)])
        priors[label] = (vector, bound)
    cases = (
        ("severe_strip", "focus"), ("severe_strip", "pointing"), ("severe_strip", "focus_pointing"),
        ("unmasked", "focus_pointing"), ("fixed_shells", "focus_pointing"),
        ("resizing_shells", "focus"), ("resizing_shells", "focus_pointing"),
        ("masked_blank", "focus_pointing"), ("paired_alias", "focus_pointing"),
    )
    catalog_cache = {}

    def sample(draw, mask, shift, width, present):
        key = draw, bool(mask.any()), tuple(shift), width, present
        if key not in catalog_cache:
            f = glow_pairs._render(base, shift, width, optics[draw], first_light if draw == 0 else second_light,
                                   background, mask, noise[draw], present)
            catalog_cache[key] = f, _catalogs(f, pattern)
        return catalog_cache[key]

    observed_pairs = {}
    for cohort, mode in cases:
        is_shell = cohort in ("fixed_shells", "resizing_shells")
        alias = cohort == "paired_alias"
        present = cohort != "masked_blank"
        mask = strip if cohort in ("severe_strip", "masked_blank", "paired_alias") else empty
        focus, dither = "focus" in mode, "pointing" in mode
        observed = actual if dither and not is_shell else (0., 0.)
        width = step if focus and cohort != "fixed_shells" else 0.
        first, (old_a, broad_a, bad, fit_a) = sample(0, mask, (0., 0.), 0., present)
        second, (old_b, broad_b, _, fit_b) = sample(1, mask, observed, width, present)
        inputs = [first.input_hashes(), second.input_hashes()]
        left, right = (replace(first, sources=[]), replace(second, sources=[])) if is_shell or alias else (first, second)
        expected = (int(np.sign(step)) if focus else 1) if present and not is_shell and not alias else 0
        for uncertainty, (estimate, bound) in (priors.items() if dither else [("none", ((0., 0.), 0.))]):
            updated, fit = refine_translation(broad_a, broad_b, estimate, bound)
            methods = (("frozen_fixed", old_a, old_b, estimate), ("broad_fixed", broad_a, broad_b, estimate),
                       ("broad_refined", broad_a, broad_b, updated))
            arms = {}
            for name, a, b, motion in methods:
                decision = glow_pairs.confirm(a, b, bad, motion, measure_width=focus)
                score = glow_pairs._assess(left, right, a, b, decision, target, expected, alias)
                applied_error = float(np.linalg.norm(np.asarray(motion) - actual)) if dither else 0.
                arms[name] = dict(decision=decision, score=score, pointing_error_px=applied_error)
            if cohort == "severe_strip":
                observed_pairs[mode, uncertainty] = (inputs, {m: a["decision"] for m, a in arms.items()})
            if alias and observed_pairs[mode, uncertainty] != (inputs, {m: a["decision"] for m, a in arms.items()}):
                raise RuntimeError("Relabeling identical paired inputs changed the measured decision")
            yield dict(seed=seed, cohort=cohort, mode=mode, uncertainty=uncertainty, inputs=inputs, arms=arms,
                       dark_inputs=[sc.sha256_array(m) for m in masters], sky_fits=[fit_a, fit_b], refinement=fit,
                       expected=expected, commanded_dither_px=float(np.linalg.norm(command)) if dither else 0.,
                       modeled_pupil_radius_change_px=float(abs(step)) if focus else 0.)


def summary(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[f"{r['cohort']}/{r['mode']}/{r['uncertainty']}"].append(r)
    out = {}
    for case, cohort in sorted(groups.items()):
        results = {}
        for name in cohort[0]["arms"]:
            scores = Counter()
            for r in cohort:
                arm = r["arms"][name]
                scores.update(arm["score"])
                scores.update({k: arm["decision"][k] for k in ("first_unmatched", "second_unmatched", "exposures", "added_exposures")})
            errors = [r["arms"][name]["pointing_error_px"] for r in cohort]
            results[name] = dict(scores, median_pointing_error_px=float(np.median(errors)), max_pointing_error_px=max(errors))
        out[case] = dict(fields=len(cohort), arms=results, mean_commanded_dither_px=float(np.mean([r["commanded_dither_px"] for r in cohort])),
                         mean_modeled_radius_change_px=float(np.mean([r["modeled_pupil_radius_change_px"] for r in cohort])),
                         refinement=dict(Counter(r["refinement"]["reason"] for r in cohort)))
    return out


def run(out, stage):
    out.mkdir(parents=True, exist_ok=False)
    modules = (glow_calibration, glow_pairs, glow_pupils, glow_residual, glow_study, metrics, profile_sweeps,
               pupil_edges, pupil_search, pupil_study, pm, sc, smooth_sky)
    paths = [Path(__file__), *(Path(m.__file__) for m in modules)]

    def hashes():
        return {p.name: profile_sweeps.sha(p) for p in paths}

    protocol = dict(dev_only=True, runtime_eligible=False, stage=stage, seeds=SEEDS[stage], sources=hashes(),
                    shape=SHAPE, uncertainty=UNCERTAINTY, exposures=2)
    profile_sweeps.dump(out / "protocol.json", protocol)
    data = out / "rows.jsonl"
    rows = []
    with data.open("x") as stream:
        for seed in SEEDS[stage]:
            for r in trials(seed):
                rows.append(r)
                print(json.dumps(r, allow_nan=False), file=stream, flush=True)
            print(f"motion layout {seed} complete", flush=True)
    if hashes() != protocol["sources"]:
        raise RuntimeError("Source changed during the experiment")
    profile_sweeps.dump(out / "summary.json", dict(cohorts=summary(rows), rows=profile_sweeps.sha(data),
                                                    protocol=profile_sweeps.sha(out / "protocol.json")))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--stage", choices=tuple(SEEDS), default="design")
    args = parser.parse_args()
    run(args.out, args.stage)


if __name__ == "__main__":
    main()
