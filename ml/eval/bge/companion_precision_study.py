"""Paired diagnosis of aperture photometry and an independent focus width."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from . import companion_precision as method
from . import companion_study as layouts
from . import companion_width as width
from . import companion_width_study as prior
from . import companions
from . import empirical_pupils as peer
from . import empirical_study as scoring
from . import profile_sweeps as io
from . import python_methods as pm
from . import scenarios as sc

FRESH = (1726477401, 1726477402)
ARMS = ("uncorrected", "analytic", "selective", "separate", "recentered")


def _image(patch, stamp):
    x = patch.x - stamp.ix0
    y = patch.y - stamp.iy0
    use = (x >= 0) & (y >= 0) & (x < stamp.data.shape[1]) & (y < stamp.data.shape[0])
    image = np.zeros_like(patch.raw, dtype=float)
    image[use] = stamp.data[y[use], x[use]]
    return image


def counterfactual(frame, source, patch, subtraction):
    """Post-decision scores using isolated truth and the actual retained noise."""
    stamp = sc.render_psf(source.psf, source.x, source.y, source.flux)
    isolated = _image(patch, stamp)
    native_sky = frame.background[patch.y, patch.x]
    retained = patch.raw.astype(float) - native_sky - frame.source_image[patch.y, patch.x]
    native = isolated + retained
    sky_adjusted = native + native_sky - patch.sky
    true_center = sc.stamp_centroid(stamp)
    stages = (
        ("isolated_true_center", isolated, true_center, True),
        ("isolated_anchor", isolated, patch.center, True),
        ("isolated_point", isolated, patch.center, False),
        ("retained_noise", native, patch.center, True),
        ("retained_noise_estimated_sky", sky_adjusted, patch.center, True),
    )
    ladder = {}
    for label, values, center, fractional in stages:
        p = method.evaluate(patch, values, center, fractional)
        ladder[label] = None if p is None else p.hfr
    footprint = np.hypot(patch.x - patch.center[0], patch.y - patch.center[1]) <= patch.aperture
    contamination = (frame.source_image[patch.y, patch.x] - isolated)[footprint]
    correction = method.removed_light(patch, subtraction)[footprint]
    image = dict(before=float(contamination @ contamination), after=float(np.sum((contamination - correction)**2)))
    ladder["image"] = image
    return ladder


def assess(spec):
    frames, known = prior._exposures(**spec)
    started = perf_counter()
    stations = tuple(
        peer.measure(companions.Exposure.measure(f.image, pm.variant_unusable_mask(f.image, f.masks)))
        for f in frames
    )
    baseline = width.trial(stations, known)
    base_s = perf_counter() - started
    phase = perf_counter()
    estimates = []
    for record in baseline:
        patches = [
            method.prepare(s.exposure, a, p)
            for s, a, p in zip(stations, record["anchors"], record["apertures"], strict=True)
        ]
        companion = record["selective_source"] or (None, None)
        readings = [method.measurements(p, m) for p, m in zip(patches, companion, strict=True)]
        if record["selective_source"] is None:
            selected, reason = record["uncorrected"], "original_width"
            recentered, recentered_reason = selected, reason
        else:
            selected, reason = method.separate(
                record["uncorrected"], record["selective"], tuple(x[0].get("raw/anchor/fractional") for x in readings)
            )
            recentered, recentered_reason = method.recentered(
                record["uncorrected"], record["selective"], tuple(x[0].get("subtracted/centroid/fractional") for x in readings)
            )
        estimates.append((patches, readings, selected, reason, recentered, recentered_reason))
    estimation_s = perf_counter() - phase

    # Truth and isolated-image counterfactuals are used only after the decisions.
    matches = [
        scoring._truth_matches([p["anchors"][i] for p in baseline], f)
        for i, f in enumerate(frames)
    ]
    faint = set(range(1, 12, 2)) if len(frames[0].sources) >= 12 and spec["ratio"] > 0 else set()
    data = []
    for i, (record, evaluated) in enumerate(zip(baseline, estimates, strict=True)):
        patches, readings, selected, reason, recentered, recentered_reason = evaluated
        j, k = [m.get(i) for m in matches]
        correct = j is not None and j == k and j not in faint
        truth = [None, None]
        diagnosis = [None, None]
        model = record["selective_source"] or (None, None)
        if correct:
            for stage, (frame, patch, source) in enumerate(zip(frames, patches, model, strict=True)):
                old = record["apertures"][stage]
                if old is not None:
                    target = frame.sources[j]
                    truth[stage] = dict(hfr=target.hfr_true_px, flux=prior._truth_flux(old, target))
                    if patch is not None:
                        diagnosis[stage] = counterfactual(frame, target, patch, source)
        out = dict(
            primary=j if correct else None, verified_link=correct, truth=truth, diagnosis=diagnosis,
            reason=reason, selected_subtraction=record["selective_source"] is not None,
            recentered_reason=recentered_reason,
        )
        for arm in ARMS:
            v = selected if arm == "separate" else recentered if arm == "recentered" else record[arm]
            proposal = record.get(f"{arm}_source")
            if arm in ("separate", "recentered"):
                proposal = record["selective_source"]
            confirmed, _ = prior._confirmed_companion(proposal, frames, j if correct else None, faint)
            out[arm] = dict(measurements=[asdict(p) if p else None for p in v], companion=confirmed)
        out["factorial"] = [
            {k: None if v is None else v.hfr for k, v in run.items()} for run, _ in readings
        ]
        data.append(out)
    return dict(
        **spec, inputs=[f.input_hashes() for f in frames], records=data,
        growing=spec["kind"] not in ("static", "single"),
        expected_primaries=len(frames[0].sources) - len(faint), base_s=base_s, estimation_s=estimation_s,
    )


def _dist(values):
    return None if not values else dict(
        count=len(values), mean=float(np.mean(values)), median=float(np.median(values)),
        p95=float(np.quantile(values, 0.95)),
    )


def summarize(rows, arms=ARMS):
    records = [r for row in rows for r in row["records"]]
    result = dict(
        fields=len(rows), expected_pairs=sum(r["expected_primaries"] for r in rows), matches=len(records),
        wrong_links=sum(not q["verified_link"] for q in records),
        reasons=dict(Counter(p["reason"] for p in records)),
        base_s=float(np.median([r["base_s"] for r in rows])),
        factorial_s=float(np.median([r["estimation_s"] for r in rows])),
    )
    if "recentered" in arms:
        result["recentered_reasons"] = dict(Counter(p["recentered_reason"] for p in records))
    for arm in arms:
        endpoint = [[], []]
        flux = [[], []]
        change = []
        worsened = better = 0
        for p in records:
            for i, (truth, prior_, current) in enumerate(zip(
                p["truth"], p["uncorrected"]["measurements"], p[arm]["measurements"], strict=True
            )):
                if truth is None or current is None:
                    continue
                err = abs(current["hfr"] - truth["hfr"])
                endpoint[i].append(err)
                flux[i].append(abs(current["flux"] / truth["flux"] - 1))
                delta = err - abs(prior_["hfr"] - truth["hfr"])
                worsened += delta > 0.10
                better += delta < -0.10
            current = p[arm]["measurements"]
            if all(current) and all(p["truth"]):
                truth = p["truth"]
                change.append(abs((current[1]["hfr"] - current[0]["hfr"]) - (truth[1]["hfr"] - truth[0]["hfr"])))
        result[arm] = dict(
            endpoint=[_dist(v) for v in endpoint], flux=[_dist(v) for v in flux],
            trend=_dist(change), endpoint_worse_0p10=worsened, endpoint_better_0p10=better,
            decisions=dict(Counter(prior._score_field(r, arm) for r in rows)),
            proposals=dict(Counter(str(p[arm]["companion"]) for p in records)),
        )
    factor = {}
    common = []
    for p in records:
        if not p["selected_subtraction"]:
            continue
        for t, c, f in zip(p["truth"], p["diagnosis"], p["factorial"], strict=True):
            if t and c and all(v is not None for k,v in c.items() if k != "image") and len(f) == 8 and all(v is not None for v in f.values()):
                common.append((t["hfr"], c, f))
    if common:
        for k in common[0][2]:
            factor[k] = _dist([abs(f[k] - truth) for truth, _, f in common])
        contrasts = {
            "aperture": [(c["isolated_true_center"] - t) for t, c, _ in common],
            "centering": [c["isolated_anchor"] - c["isolated_true_center"] for _, c, _ in common],
            "pixel_centers": [c["isolated_point"] - c["isolated_anchor"] for _, c, _ in common],
            "retained_noise": [c["retained_noise"] - c["isolated_anchor"] for _, c, _ in common],
            "sky_fit": [c["retained_noise_estimated_sky"] - c["retained_noise"] for _, c, _ in common],
            "unsubtracted_blend": [f["raw/anchor/fractional"] - c["retained_noise_estimated_sky"] for _, c, f in common],
            "subtraction_residual": [f["subtracted/anchor/fractional"] - c["retained_noise_estimated_sky"] for _, c, f in common],
        }
        result["counterfactual"] = {k: dict(signed=_dist(v), absolute=_dist([abs(z) for z in v])) for k, v in contrasts.items()}
        result["selected_image_energy"] = {
            k: sum(c["image"][k] for _, c, _ in common) for k in ("before", "after")
        }
    result["factorial_selected_endpoints"] = factor
    return result


def plans(draw):
    for p in prior.plans("fresh"):
        if draw == "replay":
            yield p
        else:
            seed = FRESH[0] if p["seed"] == prior.FRESH[0] else FRESH[1]
            yield dict(p, seed=seed)


def run(output, draw):
    output.mkdir(exist_ok=False, parents=True)
    schedule = list(plans(draw))
    sources = layouts._sources()
    io.dump(output / "protocol.json", dict(
        dev_only=True, runtime_eligible=False, draw=draw, fields=len(schedule),
        seeds=sorted({p["seed"] for p in schedule}), sources=sources,
    ))
    groups = {}
    with (output / "cases.jsonl").open("x") as stream:
        for spec in schedule:
            row = assess(spec)
            groups.setdefault(spec["kind"], []).append(row)
            print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=stream, flush=True)
    if sources != layouts._sources():
        raise ValueError("Source changed during the width experiment")
    io.dump(output / "summary.json", {k: summarize(v) for k, v in groups.items()})
    io.dump(output / "hashes.json", {k: io.sha(output / k) for k in ("protocol.json", "cases.jsonl", "summary.json")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--draw", choices=("replay", "fresh"), required=True)
    run(**vars(cli.parse_args()))
