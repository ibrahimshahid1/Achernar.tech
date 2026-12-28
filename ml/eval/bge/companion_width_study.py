"""Two-station development comparison of independent bright-primary photometry."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from . import companion_dither_study as dither
from . import companion_study as layouts
from . import companion_width as width
from . import companions
from . import empirical_pupils as peer
from . import empirical_study as scoring
from . import profile_sweeps as io
from . import python_methods as pm
from . import scenarios as sc

ARMS = ("uncorrected", "analytic", "selective")
DESIGN = (1726476201,)
FRESH = (1726476301, 1726476302)


def _exposures(seed, index, radius, ratio, distance, kind):
    if kind not in ("single", "static"):
        frames, known, _ = dither.exposures(seed, index, radius, ratio, distance, kind)
        return frames, known
    first = next(layouts.images(seed, index, radius, ratio, distance, varied=True))
    if kind == "single":
        first = scoring._control(first, "single")
    dx, dy = dither._vector(index)
    stars = [(s.x + dx, s.y + dy, s.flux, s.psf) for s in first.sources]
    second = sc._v2_frame(
        f"dev_width_{seed}_{index}", "Stationary optical width", seed, index * 5 + 2,
        sc.SPLIT_DEV, "dev_companion_width", stars, {}, first.width, first.height,
        sky=first.background, sigma_adu=float(np.median(first.noise_std)),
    )
    return (first, second), dither.method.Dither(dx, dy)


def _truth_flux(aperture, source):
    stamp = sc.render_psf(source.psf, source.x, source.y, source.flux)
    x, y = aperture.x - stamp.ix0, aperture.y - stamp.iy0
    take = (x >= 0) & (y >= 0) & (x < stamp.data.shape[1]) & (y < stamp.data.shape[0])
    return float(stamp.data[y[take], x[take]].sum())


def _confirmed_companion(pair, frames, primary, secondaries):
    if pair is None:
        return None, None
    seen = [
        scoring._truth_matches([asdict(m.candidate)], f).get(0)
        for m, f in zip(pair, frames, strict=True)
    ]
    if primary is None or primary + 1 not in secondaries or seen != [primary + 1, primary + 1]:
        return False, None
    flux_errors = [
        abs(m.candidate.flux_adu / f.sources[primary + 1].flux_rendered - 1.0)
        for m, f in zip(pair, frames, strict=True)
    ]
    return True, flux_errors


def assess(spec):
    frames, known = _exposures(**spec)
    start = perf_counter()
    stations = tuple(
        peer.measure(companions.Exposure.measure(f.image, pm.variant_unusable_mask(f.image, f.masks)))
        for f in frames
    )
    preparation_s = perf_counter() - start
    start = perf_counter()
    raw = width.trial(stations, known)
    study_s = perf_counter() - start
    kind = spec["kind"]
    secondaries = set(range(1, 12, 2)) if spec["ratio"] > 0 and len(frames[0].sources) >= 12 else set()
    primaries = set(range(len(frames[0].sources))) - secondaries
    matches = [
        scoring._truth_matches([q["anchors"][i] for q in raw], f)
        for i, f in enumerate(frames)
    ]
    records = []
    for i, result in enumerate(raw):
        j, k = [stage.get(i) for stage in matches]
        truth_id = j if j == k and j in primaries else None
        targets = [None, None]
        if truth_id is not None:
            for station, aperture in enumerate(result["apertures"]):
                if aperture is not None:
                    source = frames[station].sources[truth_id]
                    targets[station] = dict(hfr=source.hfr_true_px, flux=_truth_flux(aperture, source))
        record = dict(
            verified_link=truth_id is not None,
            primary=truth_id,
            reasons=result["reasons"],
            truth=targets,
        )
        for arm in ARMS:
            candidate = result.get(f"{arm}_source")
            estimates = [None if p is None else asdict(p) for p in result[arm]]
            confirmed, flux_errors = _confirmed_companion(candidate, frames, truth_id, secondaries)
            record[arm] = dict(
                measurements=estimates,
                companion=confirmed, companion_flux_errors=flux_errors,
            )
        records.append(record)
    return dict(
        **spec, input_hashes=[f.input_hashes() for f in frames],
        expected_primaries=len(primaries), growing=kind not in ("static", "single"),
        preparation_s=preparation_s, study_s=study_s, records=records,
    )


def _distribution(values):
    if not values:
        return None
    return dict(mean=float(np.mean(values)), median=float(np.median(values)), p95=float(np.quantile(values, 0.95)))


def _score_field(row, arm):
    paired = [p for p in row["records"] if all(p[arm]["measurements"])]
    shifts = [
        p[arm]["measurements"][1]["hfr"] - p[arm]["measurements"][0]["hfr"]
        for p in paired
    ]
    if len(shifts) < 3:
        return "insufficient"
    median = float(np.median(shifts))
    agrees = [p for p, change in zip(paired, shifts, strict=True) if abs(change - median) <= 0.75]
    if len(agrees) < 3 or len(agrees) < 0.75 * len(shifts):
        return "disagreement"
    if abs(median) < 1.0:
        return "small_change"
    if not row["growing"] or median < 0 or any(not p["verified_link"] for p in agrees):
        return "unverified_positive"
    truth = float(np.median([p["truth"][1]["hfr"] - p["truth"][0]["hfr"] for p in agrees]))
    return "verified_growth" if abs(median - truth) <= 0.75 else "unverified_positive"


def summarize(rows):
    records = [p for r in rows for p in r["records"]]
    result = dict(
        fields=len(rows), expected_pairs=sum(r["expected_primaries"] for r in rows),
        links=len(records), wrong_links=sum(not p["verified_link"] for p in records),
        reasons=dict(Counter(p["reasons"][-1] for p in records)),
        preparation_s=float(np.median([r["preparation_s"] for r in rows])),
        study_s=float(np.median([r["study_s"] for r in rows])),
    )
    for arm in ARMS:
        fluxes = [[], []]
        widths = [[], []]
        trend, endpoint_worse, trend_worse = [], 0, 0
        changed = 0
        for p in records:
            rec, old, truth = p[arm]["measurements"], p["uncorrected"]["measurements"], p["truth"]
            changed += rec != old
            for i, (a, b, t) in enumerate(zip(rec, old, truth, strict=True)):
                if a is None or t is None:
                    continue
                widths[i].append(abs(a["hfr"] - t["hfr"]))
                fluxes[i].append(abs(a["flux"] / t["flux"] - 1.0))
                endpoint_worse += abs(a["hfr"] - t["hfr"]) - abs(b["hfr"] - t["hfr"]) > 0.10
            if all(rec) and all(truth):
                actual = truth[1]["hfr"] - truth[0]["hfr"]
                delta = rec[1]["hfr"] - rec[0]["hfr"]
                baseline = old[1]["hfr"] - old[0]["hfr"]
                trend.append(abs(delta - actual))
                trend_worse += abs(delta - actual) - abs(baseline - actual) > 0.10
        result[arm] = dict(
            changed_pairs=changed, primary_widths=[len(x) for x in widths], primary_trends=len(trend),
            hfr_absolute_px=[_distribution(y) for y in widths], aperture_fraction=[_distribution(y) for y in fluxes],
            trend_absolute_px=_distribution(trend), endpoint_regressions_over_0p10=endpoint_worse,
            trend_regressions_over_0p10=trend_worse,
            proposals=dict(Counter(str(p[arm]["companion"]) for p in records)),
            counterpart_flux_error=_distribution([
                e for p in records for e in (p[arm].get("companion_flux_errors") or [])
            ]),
            counterpart_flux_verified=sum(
                max(p[arm].get("companion_flux_errors") or [float("inf")]) <= 0.20 for p in records
            ),
            fields=dict(Counter(_score_field(r, arm) for r in rows)),
        )
    return result


def plans(draw):
    for seed in DESIGN if draw == "design" else FRESH:
        for i, (r, ratio, distance) in enumerate(product((18, 26, 34), (0.06, 0.12), (0.65, 1.0))):
            yield dict(seed=seed, index=i, radius=r, ratio=ratio, distance=distance, kind="dithered_star")
        for i, kind in enumerate(("isolated", "single", "static", "fixed_shell", "moving_shell", "masked", "crowded")):
            yield dict(seed=seed, index=30+i, radius=26 if i % 2 else 34,
                       ratio=0.0 if kind in ("isolated", "single") else 0.12, distance=0.65, kind=kind)


def run(output, draw):
    output.mkdir(parents=True, exist_ok=False)
    inputs = list(plans(draw))
    hashes = layouts._sources()
    io.dump(output / "protocol.json", dict(dev_only=True, runtime_eligible=False, draw=draw,
        layouts=len(inputs), seeds=sorted({p["seed"] for p in inputs}), sources=hashes))
    groups = {}
    with (output / "cases.jsonl").open("x") as stream:
        for p in inputs:
            row = assess(p)
            groups.setdefault(p["kind"], []).append(row)
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=stream, flush=True)
    if hashes != layouts._sources():
        raise ValueError("Sources changed during the width comparison")
    io.dump(output / "summary.json", {k: summarize(v) for k, v in groups.items()})
    io.dump(output / "hashes.json", {name: io.sha(output / name) for name in ("protocol.json", "cases.jsonl", "summary.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--draw", required=True, choices=("design", "fresh"))
    run(**vars(parser.parse_args()))
