"""Development check of stellar half-flux radii on diffuse emission.

A local plane is a nuisance term for an accepted compact star. It never
changes the sky map, the measured catalogue or which stars can vote.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from . import (annular_aperture, integrated_profile, metrics, noise_challenge, profile_sweeps,
               python_methods, scenarios, sky_support, smooth_sky, smooth_study)


def initial_plane(delta, sigma, dx, dy):
    """Initialize the joint fit with a clipped, well-covered outer annulus."""
    radius = np.hypot(dx, dy)
    ring = (radius >= 8) & (radius <= 11)
    if ring.sum() < 150:
        return None
    values = delta[ring].astype(float)
    noise = sigma[ring].astype(float)
    design = np.column_stack([np.ones_like(values), dx[ring], dy[ring]])
    keep = np.ones_like(values, bool)
    for _ in range(3):
        params = np.linalg.lstsq(design[keep], values[keep], rcond=None)[0]
        keep = np.abs(values-design @ params) < 3*noise
        if keep.mean() < .85:
            return None
    sectors, _ = np.histogram(np.arctan2(dy[ring][keep], dx[ring][keep]), bins=8, range=(-np.pi, np.pi))
    if params[0] < .75*np.median(noise) or min(sectors) < 10:
        return None
    return params


def refit(crop, level, sigma, center, reference):
    """Return a supported local width or decline the change for this crop."""
    if not (np.isfinite(crop).all() and np.isfinite(level).all()
            and np.isfinite(sigma).all() and (sigma > 0).all()):
        return None
    x, y = center
    yy, xx = np.indices(crop.shape)
    dx, dy = xx-x, yy-y
    initial = initial_plane(crop-level, sigma, dx, dy)
    if initial is None:
        return None
    corrected = level + initial[0] + initial[1]*dx + initial[2]*dy
    fit = integrated_profile.fit_profile(crop, corrected, sigma, sampled=True, fit_plane=True)
    if fit["reason"] is not None or fit["fitted_snr"] < 30 or fit["reduced_chi2"] > 1.5:
        return None
    # Reject a pedestal that can instead be explained by the wings. The
    # residual plane is expressed about the integer center of the crop.
    cy, cx = (size//2 for size in crop.shape)
    offset, sx, sy = fit["residual_plane"]
    pedestal = initial[0] + offset + sx*(x-cx) + sy*(y-cy)
    width = fit["sampled_hfr_px"]
    noise = float(np.median(sigma))
    if (pedestal < .5*noise or width is None or abs(width/reference-1) > .25
            or np.hypot(fit["center_xy"][0]-x, fit["center_xy"][1]-y) > .75):
        return None
    return dict(model=fit["model"], reference=reference, pedestal=pedestal, noise=noise, after=width)


def refine(image, bad, sampled, *, soft_reference=False):
    """Use only other successful single-source fits as compact references."""
    sky = sampled["estimate"]
    measurement = sampled["measurement"]
    stars = measurement["accepted"]
    if not stars:
        return sampled, []
    anchors = {j: stars[j]["hfr_px"] for j in sampled["compact_fits"]
               if stars[j]["family_size"] == 1 and stars[j]["hfr_px"] <= 3.2}
    # Keep the original references on mixed fields. Accept a larger scale
    # only when every successful compact-profile fit supports that band.
    if soft_reference and not anchors and all(3.2 < stars[j]["hfr_px"] <= 4.25
                                             for j in sampled["compact_fits"]):
        anchors = {j: stars[j]["hfr_px"] for j in sampled["compact_fits"] if stars[j]["family_size"] == 1}
    if len(anchors) < 3:
        return sampled, []
    invalid = sky.spatial_background.invalid_mask
    excluded = bad if invalid is None else bad | invalid
    revised, changes = list(stars), []
    for index, star in enumerate(stars):
        if star["family_size"] != 1 or index in sampled["annular_fits"] or star.get("annulus_exempt"):
            continue
        others = np.array([width for j, width in anchors.items() if j != index])
        if len(others) < 3:
            continue
        reference = float(np.median(others))
        if np.quantile(abs(others-reference), .75) > .15*reference:
            continue
        x, y = star["x"], star["y"]
        candidates = [p for p in measurement["focus_candidates"]
                      if p["family_size"] == 1 and np.hypot(p["x"]-x, p["y"]-y) < .01]
        if len(candidates) != 1:
            raise ValueError("Accepted source has no unique parent")
        cut = profile_sweeps.star_crop(candidates[0], *image.shape[::-1])
        if excluded[cut].any():
            continue
        center = x-cut[1].start, y-cut[0].start
        found = refit(image[cut], sky.back[cut], sky.rms[cut], center, reference)
        if found is not None:
            revised[index] = dict(star, hfr_px=found["after"])
            changes.append(dict(found, index=index, before=star["hfr_px"]))
    if not changes:
        return sampled, []
    median = float(np.median([s["hfr_px"] for s in revised]))
    return dict(sampled, measurement=dict(measurement, accepted=revised, frame_hfr_median_px=median)), changes


def evaluate(frame, *, soft_reference=False):
    if frame.metadata.get("split", "dev") != "dev" or not frame.image.size:
        raise ValueError("Nonempty development frames only")
    results, _ = smooth_study.measure(frame, refit_noise=True)
    bad = python_methods.variant_unusable_mask(frame.image, frame.masks)
    before = results["sampled"]
    after, changes = refine(frame.image, bad, before)
    if soft_reference:
        # This contrast measures only additional changes beyond the
        # compact correction. Both calls use the same initial catalogue.
        before, prior = after, changes
        after, revised = refine(frame.image, bad, results["sampled"], soft_reference=True)
        if any(change not in revised for change in prior):
            raise ValueError("A supported compact correction was lost")
        changes = [change for change in revised if change not in prior]
    old = before["measurement"]["accepted"] or []
    new = after["measurement"]["accepted"] or []
    if any(dict(s, hfr_px=None) != dict(t, hfr_px=None) for s, t in zip(old, new, strict=True)):
        raise ValueError("Focus support changed during photometry")
    # Only scoring sees scene sources. Use the same matches for both widths.
    stars = [s.to_json() for s in frame.sources if s.kind == "star"]
    matched = metrics.match_greedy([(s["x"], s["y"]) for s in old], [(s["x"], s["y"]) for s in stars],
                                   [metrics.truth_match_radius(s) for s in stars])
    errors = []
    for i, j, _ in matched:
        radius = stars[j]["hfr_true_px"]
        if radius:
            errors.append(dict(star_id=stars[j]["id"], index=i, true=radius,
                               before=old[i]["hfr_px"]/radius-1, after=new[i]["hfr_px"]/radius-1))
    arms = {k: smooth_study.score(frame, v) for k, v in
            (("v1", results["v1"]), ("before", before), ("after", after))}
    return dict(name=frame.id, seed=frame.metadata.get("seed"), arms=arms, errors=errors,
                changes=changes, inputs=frame.input_hashes())


def variants(seed, *, soft_reference=False):
    """Hold positions, fluxes, diffuse emission and noise fixed across star profiles."""
    scene = scenarios.extended_emission(seed)
    yield "gaussian", scene
    stars = [s for s in scene.sources if s.kind == "star"]

    def render(profiles):
        return scenarios.add_stars(scene.image.shape, [(s.x, s.y, s.flux, profiles[j % len(profiles)])
                                                       for j, s in enumerate(stars)])

    psfs = noise_challenge.PSFS
    original, _ = render([psfs["gaussian"]])
    for name in ("moffat", "pupil", "soft", "mixed", "sharp"):
        if soft_reference and name == "sharp":
            continue
        profiles = ([psfs[k] for k in ("gaussian", "sharp", "soft", "pupil")]
                    if name == "mixed" else [psfs[name]])
        signal, sources = render(profiles)
        sources.extend(replace(s) for s in scene.sources if s.kind != "star")
        scenarios.assign_blend_groups(sources, 10.)
        metadata = dict(scene.metadata, split="dev", params=dict(scene.metadata["params"], psf=profiles))
        field = replace(scene, id=scene.id+"-"+name, metadata=metadata, sources=sources,
                        image=(scene.image-original+signal).astype(scene.image.dtype),
                        source_image=(scene.source_image-original+signal).astype(scene.source_image.dtype))
        yield name, field
        if soft_reference and name == "moffat":
            profiles = [dict(psfs[name], fwhm_px=6.)]
            broad, sources = render(profiles)
            sources.extend(replace(s) for s in scene.sources if s.kind != "star")
            scenarios.assign_blend_groups(sources, 10.)
            metadata = dict(scene.metadata, split="dev", params=dict(scene.metadata["params"], psf=profiles))
            yield "broad_moffat", replace(
                field, id="extended-broad-moffat", metadata=metadata, sources=sources,
                image=(field.image-signal+broad).astype(scene.image.dtype),
                source_image=(field.source_image-signal+broad).astype(scene.source_image.dtype))


def summary(rows):
    pairs = [p for r in rows for p in r["errors"]]
    out = dict(frames=len(rows), changed=sum(len(r["changes"]) for r in rows), matched=len(pairs),
               better=sum(abs(p["before"]) > abs(p["after"]) for p in pairs),
               worse=sum(abs(p["before"]) < abs(p["after"]) for p in pairs))
    for k in ("before", "after"):
        values = np.abs([p[k] for p in pairs])
        out[k] = dict(a8=smooth_study.compare(rows, k), over_half=int((values > .5).sum()),
                      mean=float(values.mean()) if values.size else None,
                      median=float(np.median(values)) if values.size else None,
                      p95=float(np.quantile(values, .95)) if values.size else None)
    return out


def run(out, *, replicate=False, soft_reference=False):
    if replicate and soft_reference:
        raise ValueError("Separate the compact repeat and soft reference comparison")
    seeds = list(range(1726437801, 1726437821) if replicate else range(1726437501, 1726437513))
    if soft_reference:
        seeds = list(range(1726438301, 1726438321))
    extra = [] if replicate or soft_reference else [*range(1726434101, 1726434131), *range(1726437401, 1726437431)]
    out.mkdir(parents=True, exist_ok=False)
    modules = (scenarios, metrics, profile_sweeps, smooth_study, smooth_sky, sky_support,
               python_methods, annular_aperture, integrated_profile, noise_challenge)
    paths = [Path(__file__), *(Path(m.__file__) for m in modules)]

    def hashes():
        return {path.name: profile_sweeps.sha(path) for path in paths}

    profiles = dict(noise_challenge.PSFS)
    if soft_reference:
        profiles["broad_moffat"] = dict(profiles["moffat"], fwhm_px=6.)
    protocol = dict(dev_only=True, runtime_eligible=False, replicate=replicate, seeds=seeds,
                    soft_reference=soft_reference, extra_gaussian=extra, sources=hashes(), profiles=profiles)
    profile_sweeps.dump(out/"protocol.json", protocol)
    groups = {}
    with (out/"rows.jsonl").open("x") as stream:
        def record(group, frame):
            row = evaluate(frame, soft_reference=soft_reference)
            groups.setdefault(group, []).append(row)
            print(json.dumps(dict(row, group=group), allow_nan=False), file=stream, flush=True)

        for seed in seeds:
            for group, frame in variants(seed, soft_reference=soft_reference):
                record(group, frame)
        for j, seed in enumerate(extra):
            record("initial" if j < 30 else "repeat", scenarios.extended_emission(seed))
        if not replicate and not soft_reference:
            for frame in smooth_study.development_frames():
                if frame.image.size:
                    record("reference", frame)
    if hashes() != protocol["sources"]:
        raise ValueError("Sources changed while measuring")
    results = {k: summary(rows) for k, rows in groups.items()}
    profile_sweeps.dump(out/"summary.json", dict(groups=results, protocol=profile_sweeps.sha(out/"protocol.json"),
                                                  rows=profile_sweeps.sha(out/"rows.jsonl")))
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--replicate", action="store_true")
    modes.add_argument("--soft-reference", action="store_true")
    for group, scores in run(**vars(cli.parse_args())).items():
        print(group, scores["matched"], scores["changed"], scores["better"], scores["worse"],
              scores["before"]["over_half"], scores["after"]["over_half"])
