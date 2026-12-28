"""Held-apart small-width-change trials using the frozen companion estimators."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
from itertools import product
import json
from pathlib import Path

import numpy as np

from . import companion_direction as direction
from . import companion_dither_study as dither
from . import companion_precision as precision
from . import companion_study as layouts
from . import companion_width as width
from . import companions
from . import empirical_pupils as peer
from . import empirical_study as scoring
from . import profile_sweeps as io
from . import python_methods as pm
from . import scenarios as sc

SEEDS = (1726478301, 1726478302)
STEPS = (-0.33, -0.25, 0.0, 0.25, 0.33)
ARMS = ("uncorrected", "analytic", "selective", "separate", "recentered")


def _isolated(frame):
    truth = frame.sources[::2]
    primary, _ = sc.add_stars(frame.image.shape, [(p.x, p.y, p.flux, p.psf) for p in truth])
    return replace(
        frame, image=(frame.image.astype(float) - frame.source_image.astype(float) + primary).astype(np.float32),
        source_image=primary.astype(np.float32), sources=truth,
    )


def _observations(seed, index, radius, ratio, delta, kind):
    layout = 100 + (index - 100) // len(STEPS) if kind == "blend" else index
    distance = 0.65 if layout % 2 == 0 else 1.0
    first = next(layouts.images(seed, layout, radius, ratio, distance, varied=True))
    if kind == "crowded":
        first = scoring._control(first, "crowded")
    dx, dy = dither._vector(layout)
    sx, sy = (0.0, 0.0) if kind == "fixed_shell" else (dx, dy)
    stars = [(s.x + sx, s.y + sy, s.flux, dict(s.psf, r_out_px=s.psf["r_out_px"] + delta))
             for s in first.sources]
    second = sc._v2_frame(
        f"dev_close_{seed}_{index}", "Close paired width decision", seed, layout * 5 + 2,
        sc.SPLIT_DEV, "dev_companion_direction", stars, {}, first.width, first.height,
        sky=first.background, sigma_adu=float(np.median(first.noise_std)),
    )
    if kind == "masked":
        bad = np.zeros(second.image.shape, dtype=bool)
        for s in second.sources[1::4]:
            x, y = round(s.x), round(s.y)
            bad[y-2:y+3, x-2:x+3] = True
        second = replace(second, masks=dict(second.masks, bad_pixel=bad))
    if kind in ("fixed_shell", "moving_shell"):
        first, second = replace(first, sources=[]), replace(second, sources=[])
    return (first, second), dither.method.Dither(dx, dy)


def _widths(stations, record):
    output = {k: record[k] for k in ("uncorrected", "analytic", "selective")}
    proposal = record["selective_source"]
    if proposal is None:
        output["separate"] = output["recentered"] = record["uncorrected"]
        return output, "original_width"
    raw_readings, centered_readings = [], []
    for station, anchor, aperture, source in zip(
        stations, record["anchors"], record["apertures"], proposal, strict=True
    ):
        p = precision.prepare(station.exposure, anchor, aperture)
        if p is None:
            raw_readings.append(None)
            centered_readings.append(None)
            continue
        value = p.raw - p.sky
        corrected = value - precision.removed_light(p, source)
        center = precision.centroid(p, corrected)
        raw_readings.append(precision.evaluate(p, value, p.center, True))
        centered_readings.append(None if center is None else precision.evaluate(p, corrected, center, True))
    output["separate"], _ = precision.separate(record["uncorrected"], record["selective"], raw_readings)
    output["recentered"], reason = precision.recentered(record["uncorrected"], record["selective"], centered_readings)
    return output, reason


def analyze(frames, dither_, kind, delta):
    stations = tuple(
        peer.measure(companions.Exposure.measure(f.image, pm.variant_unusable_mask(f.image, f.masks)))
        for f in frames
    )
    records = width.trial(stations, dither_)
    estimates = [_widths(stations, r) for r in records]
    # Optical truth is read after every width estimate and association.
    ids = [
        scoring._truth_matches([r["anchors"][i] for r in records], f)
        for i, f in enumerate(frames)
    ]
    primaries = set(range(len(frames[0].sources))) if kind == "isolated" else set(range(0, min(12, len(frames[0].sources)), 2))
    true_shift = {i: frames[1].sources[i].hfr_true_px - frames[0].sources[i].hfr_true_px for i in primaries}
    truth = float(np.median(list(true_shift.values()))) if true_shift else None
    linked = [
        ids[0][i] if i in ids[0] and ids[0][i] == ids[1].get(i) and ids[0][i] in primaries else None
        for i in range(len(records))
    ]
    arms = {}
    for arm in ARMS:
        valid = [
            (i, estimates[i][0][arm]) for i in range(len(records))
            if all(x is not None for x in estimates[i][0][arm])
        ]
        changes = [p[1].hfr - p[0].hfr for _, p in valid]
        # Decisions use every eligible measured link, including any incorrect identity.
        acts = {k: direction.decide(changes, rule) for k, rule in direction.RULES.items()}
        trials = {}
        for rule_name, (decision, median, support) in acts.items():
            rule = direction.RULES[rule_name]
            actual = direction.sign(truth, rule.deadband_px) if truth is not None else None
            correct_links = sum(linked[valid[j][0]] is not None for j in support)
            trials[rule_name] = dict(
                outcome=direction.score(decision, correct_links == len(support), actual, delta == 0),
                practical_target_outcome=direction.score(
                    decision, correct_links == len(support),
                    direction.sign(truth, direction.PRACTICAL.deadband_px) if truth is not None else None,
                    delta == 0,
                ),
                decision=decision, truth=actual, estimate=median, support=len(support),
                verified_support=correct_links,
            )
        observed = [v for (i, _), v in zip(valid, changes, strict=True) if linked[i] is not None]
        optical = [true_shift[linked[i]] for i, _ in valid if linked[i] is not None]
        arms[arm] = dict(
            gates=trials, tracks=len(valid), wrong_tracks=len(valid) - len(observed),
            track_errors=[a - b for a, b in zip(observed, optical, strict=True)],
            verified_median_error=float(np.median(observed) - np.median(optical)) if optical else None,
        )
    return dict(
        kind=kind, truth_hfr_change=truth, expected_links=len(primaries), matches=len(records),
        width_routes=dict(Counter(reason for _, reason in estimates)), arms=arms,
        inputs=[f.input_hashes() for f in frames],
    )


def plans(seed):
    for i, (radius, ratio, delta) in enumerate(product((18, 26, 34), (0.06, 0.12), STEPS)):
        yield dict(seed=seed, index=100 + i, radius=radius, ratio=ratio, delta=delta, kind="blend")
    for i, kind in enumerate(("fixed_shell", "moving_shell", "masked", "crowded")):
        yield dict(seed=seed, index=200 + i, radius=26, ratio=0.12, delta=0.33, kind=kind)


def _errors(values):
    if not values:
        return None
    errors = np.abs(values)
    return dict(n=len(values), median=float(np.median(errors)), p95=float(np.quantile(errors, 0.95)))


def summary(rows):
    out = dict(
        fields=len(rows), median_errors={}, decisions={}, transitions={},
        expected_tracks=sum(r["expected_links"] for r in rows),
        revised_routes={},
    )
    routes = Counter()
    for row in rows:
        routes.update(row["width_routes"])
    out["revised_routes"] = dict(routes)
    for arm in ARMS:
        series = [r["arms"][arm] for r in rows]
        out["median_errors"][arm] = dict(
            field=_errors([q["verified_median_error"] for q in series if q["verified_median_error"] is not None]),
            track=_errors([e for q in series for e in q["track_errors"]]),
            wrong_tracks=sum(q["wrong_tracks"] for q in series),
        )
        out["decisions"][arm] = {
            name: dict(Counter(q["gates"][name]["outcome"] for q in series)) for name in direction.RULES
        }
        out["decisions"][arm]["legacy_on_practical_target"] = dict(Counter(
            q["gates"]["legacy"]["practical_target_outcome"] for q in series
        ))
        if arm != "uncorrected":
            out["transitions"][arm] = {
                name: dict(Counter(
                    r["arms"]["uncorrected"]["gates"][name]["outcome"] + "→" + r["arms"][arm]["gates"][name]["outcome"]
                    for r in rows
                )) for name in direction.RULES
            }
    return out


def run(output, seed):
    output.mkdir(exist_ok=False, parents=True)
    specs = list(plans(seed))
    hashes = layouts._sources()
    io.dump(output / "protocol.json", dict(
        dev_only=True, runtime_eligible=False, seed=seed, rules={k: asdict(v) for k, v in direction.RULES.items()},
        sources=hashes, paired_views_per_seed=30,
    ))
    groups = {}
    with (output / "cases.jsonl").open("x") as stream:
        for s in specs:
            frames, known = _observations(**s)
            views = [(s["kind"], frames)]
            if s["kind"] == "blend":
                views.append(("isolated", tuple(_isolated(f) for f in frames)))
            for label, pair in views:
                row = dict(s, kind=label)
                row.update(analyze(pair, known, label, s["delta"]))
                groups.setdefault(label, []).append(row)
                print(json.dumps(row, separators=(",", ":"), allow_nan=False), file=stream, flush=True)
    if hashes != layouts._sources():
        raise ValueError("Source changed during the direction comparison")
    io.dump(output / "summary.json", {k: summary(v) for k, v in groups.items()})
    io.dump(output / "hashes.json", {k: io.sha(output / k) for k in ("protocol.json","cases.jsonl","summary.json")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--seed", type=int, choices=SEEDS, required=True)
    run(**vars(cli.parse_args()))
