"""Fresh development draws for residual A9 bias and broad-pupil photometry."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
import json

import numpy as np
from scipy import ndimage

from . import glow_calibration as calibration, glow_residual as residual, glow_study as prior
from . import glow_pupils, metrics, profile_sweeps, pupil_edges, pupil_search, pupil_study
from . import python_methods as pm, scenarios as sc, smooth_sky, smooth_study as sky


SEEDS = {"design": tuple(range(1828012601, 1828012605)), "validation": tuple(range(1828012751, 1828012763))}
SHAPE = (sc.DEFAULT_HEIGHT, sc.DEFAULT_WIDTH)


def masters(seed):
    glow, dark, _ = prior.scene_glow(SHAPE, seed)
    bad = np.zeros(SHAPE, dtype=bool)
    first, second = prior.stream_masters(dark, seed)
    matched_dark = prior.stream_masters(glow, seed + 44861)
    matched = (matched_dark[0] + matched_dark[1]) * .5
    matched -= np.median(matched)
    flat_dark = np.mean(prior.stream_masters(np.zeros_like(glow), seed + 40377), axis=0)
    flat_dark -= np.median(flat_dark)
    # Wrong morphology as well as a shift outside the calibrated search.
    wrong = ndimage.shift(dark.T, (60, 42), order=1, mode="nearest", prefilter=False).T
    wrong = ndimage.gaussian_filter(wrong, (5., 26.))
    pattern = calibration.dark_pattern(first, second, bad)
    mismatched = calibration.dark_pattern(*prior.stream_masters(wrong, seed + 751), bad)
    if pattern is None or mismatched is None:
        raise RuntimeError("Synthetic master has insufficient independent support")
    return glow, pattern, matched, flat_dark, mismatched, [sc.sha256_array(m) for m in (first, second, *matched_dark, flat_dark)]


def _a9(frame, under, back):
    if back is None or not under.any():
        return None
    return float(np.median(np.asarray(back, dtype=float)[under] - frame.background[under]))


def background_rows(seed, dark):
    glow, pattern, _, _, _, hashes = dark
    flat = np.full(SHAPE, 1000., dtype=np.float32)
    noises = [prior.read_draw(seed, draw, SHAPE) for draw in range(2)]
    for frame in sc.mesh_study_fields(seed):
        for case, level in (("flat", flat), ("glow", flat + glow)):
            observations = [prior.observe(frame, level, noise) for noise in noises]
            excludes = [pm.variant_unusable_mask(f.image, f.masks) for f in observations]
            common_bad = excludes[0] | excludes[1]
            single = [calibration.fit_level(f.image, bad, pattern) for f, bad in zip(observations, excludes, strict=True)]
            pooled = calibration.fit_level((observations[0].image + observations[1].image) * .5, common_bad, pattern)
            for draw, (f, bad) in enumerate(zip(observations, excludes, strict=True)):
                v1 = pm.python_sep_variant_background(f.image, f.masks, "frame_wide_v1", {"bw": 64, "bh": 64},
                                                      method=sky.BASE)
                current = v1.back if v1.level_status == "measured" else None
                invalid = v1.spatial_background.invalid_mask if v1.spatial_background is not None else None
                usable = ~bad if invalid is None else ~(bad | invalid)
                under, _ = metrics.source_masks(f.source_image, f.footprint_noise(), usable)
                under &= usable
                rows = {"v1": _a9(f, under, current)}
                support = {}
                for tag, fitted in (("single", single[draw]), ("independent", single[1-draw]), ("pooled", pooled)):
                    rows[tag] = _a9(f, under, fitted[0] if fitted[0] is not None else current)
                    support[tag] = fitted[2]["reason"]
                yield dict(seed=seed, draw=draw, cohort=f"{case}/{f.metadata['footprint']}",
                           inputs=[x.input_hashes() for x in observations], dark_inputs=hashes,
                           values=rows, support=support, extra_exposures={"single": 0, "independent": 1, "pooled": 1})


def _broad_scene(seed, mesh):
    if mesh:
        return sc.mesh_study_fields(seed)[-1]
    template = prior.pupils(seed, SHAPE)
    rng = np.random.default_rng([seed, 10233])
    outer = rng.uniform(38, 42)
    stars = []
    for q in template.sources:
        profile = dict(q.psf, r_out_px=float(outer * rng.uniform(.95, 1.05)))
        stars.append((q.x, q.y, q.flux, profile))
    return sc._v2_frame("dev-r40-broad-glow", "Uneven broad Newtonian pupils under glow", seed, 0, sc.SPLIT_DEV,
                        "dev-r40-broad-glow", stars, {}, SHAPE[1], SHAPE[0])


def _pupil_baselines(frame, pattern, matched, score_sep):
    bad = pm.variant_unusable_mask(frame.image, frame.masks)
    level, _, diagnostics = calibration.fit_level(frame.image, bad, pattern)
    raw, raw_count = pupil_search.detect(frame.image, bad)
    results = {"raw_radial": raw}
    proposals = {"raw_radial": raw_count}
    for label, image in (("matched_radial", frame.image - matched),
                         ("calibrated_radial", frame.image if level is None else frame.image - level)):
        results[label], proposals[label] = pupil_search.detect(image, bad)
    results["calibrated_edges"], proposals["calibrated_edges"] = pupil_edges.detect(
        frame.image if level is None else frame.image - level, bad)
    if level is None:
        results.update(fixed_aperture=raw, broad_aperture=raw, photometry_only=raw, supplemented=raw)
    else:
        image = frame.image - level
        base = results["calibrated_radial"]
        current_peers, _ = glow_pupils.recover(image, bad, base)
        results["calibrated_peers"] = current_peers
        direct, proposed, photometry = residual.measure(image, bad, current_peers)
        results.update(fixed_aperture=direct, broad_aperture=proposed, photometry_only=photometry,
                       supplemented=glow_pupils.supplement(photometry, proposed))
    results.setdefault("calibrated_peers", raw)
    if score_sep:
        _, _, _, current, _ = sky.detection_trial(frame, 64, refit_noise=True)
        estimate = calibration.replace_level(current["estimate"], level, bad)
        measurement = pm.detect_and_gate(frame.image, frame.masks, estimate, pm.variant_star_gates(smooth_sky.METHOD),
                                         saturation_adu=frame.saturation_adu)
        results["calibrated_sep"] = measurement["accepted"] or []
    return results, diagnostics, proposals


def _truth(frame, glow):
    coords = []
    for q in frame.sources:
        stamp = sc.render_psf(q.psf, q.x, q.y, q.flux)
        centroid = sc.stamp_centroid(stamp)
        yy, xx = np.indices(stamp.data.shape)
        xx = xx + stamp.ix0
        yy = yy + stamp.iy0
        inside = (xx >= 0) & (yy >= 0) & (xx < frame.width) & (yy < frame.height)
        bright = np.zeros(inside.shape, dtype=bool)
        bright[inside] = glow[yy[inside], xx[inside]] >= .15 * glow.max()
        near = float(stamp.data[bright].sum() / stamp.data.sum()) >= .25
        coords.append(dict(centroid=centroid, glow=near))
    return coords


def _score(frame, catalog, truth):
    check = pupil_study.audit(frame, catalog)
    rows = []
    for i, j, distance, hfr in check["width"]:
        target = truth[j]
        star = catalog[i]
        photocenter = star.get("photocenter_xy", (star["x"], star["y"]))
        rows.append(dict(id=j, accurate=distance <= 1.5 and abs(hfr) <= .1, hfr_error=hfr,
                         center_error=distance, centroid_error=float(np.hypot(*(np.asarray(photocenter) - target["centroid"]))),
                         glow=target["glow"], partial=star.get("lost_area", 0.) > 0.0001))
    return dict(truth=len(truth), glow_truth=sum(q["glow"] for q in truth), matched=check["matched"],
                extra=check["miss"], accurately_measured=sum(r["accurate"] for r in rows),
                accurately_under_glow=sum(r["accurate"] and r["glow"] for r in rows), rows=rows)


def _confirmed(first, second):
    links = metrics.match_greedy([(p["x"], p["y"]) for p in first], [(p["x"], p["y"]) for p in second], [1.5] * len(second))
    return [first[i] for i, j, _ in links if abs(first[i]["hfr_px"] - second[j]["hfr_px"]) <= .55]


def pupil_rows(seed, dark):
    glow, pattern, matched, dark_flat, mismatch, hashes = dark
    flat = np.full(SHAPE, 1000., dtype=np.float32)
    on = flat + glow
    mesh, real = [_broad_scene(seed, flag) for flag in (True, False)]
    blank = replace(real, source_image=np.zeros_like(real.source_image), sources=[])
    target = max(real.sources, key=lambda q: glow[round(q.y), round(q.x)])
    y0, x0 = round(target.y), round(target.x)
    pin = np.zeros(SHAPE, dtype=bool)
    pin[y0 - 1:y0 + 2, x0 + 26:x0 + 30] = True
    heavy = pin.copy()
    heavy[y0 - 47:y0 + 47, x0 + 10:x0 + 20] = True
    arc = real.source_image.copy()
    yy, xx = np.ogrid[:SHAPE[0], :SHAPE[1]]
    for q in real.sources:
        disk = (xx - q.x)**2 + (yy - q.y)**2 < (1.1 * q.psf["r_out_px"])**2
        arc[disk & (xx <= q.x)] *= .12
    cases = (
        ("mesh_glow", mesh, on, None, None, pattern), ("mesh_flat", mesh, flat, None, None, pattern),
        ("real_glow", real, on, None, None, pattern), ("real_flat", real, flat, None, None, pattern),
        ("pin_mask", real, on, pin, None, pattern), ("strip_mask", real, on, heavy, None, pattern),
        ("mismatched_dark", real, on, None, None, mismatch), ("blank", blank, on, None, None, pattern),
        ("arcs", blank, on, None, arc, pattern), ("identical_shells", blank, on, None, real.source_image, pattern),
    )
    relabel = {}
    for tag, base, level, mask, impostor, chosen in cases:
        observations = []
        for draw in range(2):
            f = prior.observe(base, level, prior.read_draw(seed, draw, SHAPE), mask=mask, signal=impostor,
                              photon=not tag.startswith("mesh"))
            reference_dark = dark_flat if tag.endswith("flat") else matched
            arms, report, proposals = _pupil_baselines(f, chosen, reference_dark, tag.startswith("mesh"))
            if tag == "real_glow":
                relabel[draw] = (f.input_hashes(), arms)
            if tag == "identical_shells" and relabel[draw] != (f.input_hashes(), arms):
                raise RuntimeError("Identical shell control changed detector input or catalog")
            observations.append((f, arms, report, proposals))
        for draw, (f, arms, fit, proposals) in enumerate(observations):
            other = observations[1-draw][1]
            confirmed = {m: _confirmed(rows, other[m]) for m, rows in arms.items() if m in ("raw_radial", "calibrated_peers", "supplemented")}
            confirmed = {m + "_repeat": rows for m, rows in confirmed.items()}
            truth = _truth(f, glow)
            yield dict(cohort=tag, seed=seed, draw=draw, inputs=[v[0].input_hashes() for v in observations],
                       diagnostics=fit, dark_inputs=hashes, proposals=proposals,
                       arms={name: _score(f, rows, truth) for name, rows in dict(arms, **confirmed).items()})


def summary(rows, track):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["cohort"]].append(row)
    out = {}
    for name, cohort in sorted(grouped.items()):
        totals = {}
        if track == "background":
            for method in cohort[0]["values"]:
                eligible = [r for r in cohort if r["values"]["v1"] is not None]
                valid = [r for r in eligible if r["values"][method] is not None]
                errors = [abs(r["values"][method]) for r in valid]
                delta = [abs(r["values"][method]) - abs(r["values"]["v1"]) for r in valid]
                totals[method] = dict(median_abs_adu=float(np.median(errors)) if errors else None,
                                      compared=len(eligible), strict_losses=sum(x > 0 for x in delta)+len(eligible)-len(valid),
                                      max_delta_adu=max(delta, default=None))
        else:
            for method in cohort[0]["arms"]:
                arms = [r["arms"][method] for r in cohort]
                records = [q for a in arms for q in a["rows"]]
                errors = [abs(q["hfr_error"]) for q in records]
                centroids = [q["centroid_error"] for q in records]
                keys = ("truth", "matched", "extra", "accurately_measured", "glow_truth", "accurately_under_glow")
                paired = []
                for row in cohort:
                    baseline = {q["id"]: q for q in row["arms"]["calibrated_peers"]["rows"] if q["accurate"]}
                    revised = {q["id"]: q for q in row["arms"][method]["rows"] if q["accurate"]}
                    paired.append((baseline, revised))
                hfr_deltas = [abs(b[k]["hfr_error"]) - abs(a[k]["hfr_error"]) for a, b in paired for k in a.keys() & b.keys()]
                center_deltas = [b[k]["centroid_error"] - a[k]["centroid_error"] for a, b in paired for k in a.keys() & b.keys()]
                totals[method] = dict(**{k: sum(r[k] for r in arms) for k in keys}, partial=sum(q["partial"] for q in records),
                                      median_abs_hfr_error=float(np.median(errors)) if errors else None,
                                      median_centroid_error=float(np.median(centroids)) if centroids else None,
                                      shared=len(hfr_deltas), median_shared_hfr_delta=float(np.median(hfr_deltas)) if hfr_deltas else None,
                                      median_shared_centroid_delta=float(np.median(center_deltas)) if center_deltas else None,
                                      added=sum(len(b.keys()-a.keys()) for a,b in paired), lost=sum(len(a.keys()-b.keys()) for a,b in paired))
        out[name] = dict(frames=len(cohort), arms=totals,
                         fits=dict(Counter(r["diagnostics"]["reason"] for r in cohort)) if track == "pupils" else None)
    return out


def run(out, track, stage):
    out.mkdir(parents=True, exist_ok=False)
    modules = (calibration, residual, prior, glow_pupils, metrics, profile_sweeps, pupil_edges, pupil_search, pupil_study, pm, sc, sky)
    paths = [Path(__file__), *(Path(m.__file__) for m in modules)]

    def hashes():
        return {p.name: profile_sweeps.sha(p) for p in paths}

    protocol = dict(dev_only=True, runtime_eligible=False, stage=stage, track=track, sources=hashes(), seeds=SEEDS[stage])
    profile_sweeps.dump(out / "protocol.json", protocol)
    rows = []
    with (out / "rows.jsonl").open("x") as stream:
        for seed in SEEDS[stage]:
            for row in (background_rows if track == "background" else pupil_rows)(seed, masters(seed)):
                rows.append(row)
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            print(f"{track} layout {seed} complete", flush=True)
    if hashes() != protocol["sources"]:
        raise RuntimeError("Source changed during the experiment")
    profile_sweeps.dump(out / "summary.json", dict(cohorts=summary(rows, track), rows=profile_sweeps.sha(out / "rows.jsonl"),
                                                    protocol=profile_sweeps.sha(out / "protocol.json")))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--track", choices=("background", "pupils"), required=True)
    parser.add_argument("--stage", choices=tuple(SEEDS), default="design")
    args = parser.parse_args()
    run(args.out, args.track, args.stage)


if __name__ == "__main__":
    main()
