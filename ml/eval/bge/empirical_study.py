"""Development evaluation of empirical pupil templates and companion proposals."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
from itertools import product
import json
from pathlib import Path

import numpy as np

from . import companion_study as prior
from . import companions
from . import empirical_pupils as model
from . import metrics
from . import profile_sweeps as io
from . import python_methods as pm
from . import scenarios as sc

RATIOS = (0.06, 0.12)
DISTANCES = (0.45, 0.65, 1.0, 1.8)
FRESH_SEEDS = (1726473301, 1726473302)


def _panel(frame, seed, index, station):
    """Append a calibration region without changing the science pixels."""
    rng = np.random.default_rng([seed, index, 7719])
    stars = []
    sample = frame.sources[0].psf
    radius = float(np.median([item.psf["r_out_px"] for item in frame.sources[::2]]))
    for i in range(8):
        x = 90 + (i % 4) * 160 + rng.uniform(-4.5, 4.5)
        y = 90 + (i // 4) * 160 + rng.uniform(-4.5, 4.5)
        bright = 640000 if radius - 4 * station < 21 else 920000
        flux = bright * rng.uniform(0.92, 1.08)
        psf = dict(
            sample,
            r_out_px=radius + rng.uniform(-0.7, 0.7),
            modulation=rng.uniform(0.06, 0.14),
            hole_offset_px=rng.uniform(-0.55, 0.55, 2).tolist(),
        )
        stars.append((x, y, flux, psf))
    panel = sc._v2_frame(
        f"dev_panel_{seed}_{index}_{station}",
        "Isolated peer calibration region",
        seed, 4000 + 2 * index + station, sc.SPLIT_DEV, "dev_empirical_peers",
        stars, {}, frame.width, 340, sigma_adu=float(np.median(frame.noise_std)),
    )
    return panel.image, panel.combined_mask()


def _control(frame, kind):
    if kind == "changing_shell":
        return replace(frame, sources=[])
    if kind not in ("single", "crowded"):
        return frame
    original = frame.sources[:1] if kind == "single" else frame.sources
    stars = [(p.x, p.y, p.flux, p.psf) for p in original]
    if kind == "crowded":
        for bright, faint in zip(frame.sources[::2], frame.sources[1::2], strict=True):
            dx, dy = faint.x - bright.x, faint.y - bright.y
            stars.append((bright.x - 0.8 * dy, bright.y + 0.8 * dx, 0.63 * bright.flux, bright.psf))
    signal, truth = sc.add_stars(frame.image.shape, stars)
    return replace(
        frame, image=(frame.image - frame.source_image + signal).astype(np.float32),
        source_image=signal.astype(np.float32), sources=truth,
    )


def scene(seed, index, radius, ratio, distance, with_peers, kind):
    generator = prior.images(seed, index, radius, ratio, distance, varied=True)
    previous = next(generator)
    next(generator)
    later = next(generator)
    inputs = []
    truth = []
    for i, f in enumerate((previous, later)):
        panel = _panel(f, seed, index, i) if with_peers else None
        science = _control(f, kind)
        bad = pm.variant_unusable_mask(science.image, science.masks)
        if panel:
            data = np.concatenate([science.image, panel[0]], axis=0)
            bad = np.concatenate([bad, panel[1]], axis=0)
        else:
            data = science.image
        inputs.append((data, bad))
        truth.append(science)
    return inputs, truth


def _truth_matches(rows, truth):
    positions = [(q["x"], q["y"]) for q in rows]
    expected = [(s.x, s.y) for s in truth.sources]
    return {int(i): int(j) for i, j, _ in metrics.match_greedy(positions, expected, [1.5] * len(expected))}


def _quality(catalogues, truth, secondary, additions):
    h, w = truth[0].image.shape
    stages = [
        [p for p in rows if 0 <= p["x"] < w and 0 <= p["y"] < h]
        for rows in catalogues
    ]
    matches = [_truth_matches(rows, frame) for rows, frame in zip(stages, truth, strict=True)]
    detections = [set(m.values()) for m in matches]
    records = []
    for pair in additions:
        linked = [_truth_matches([asdict(p)], f).get(0) for p, f in zip(pair, truth, strict=True)]
        match = linked[0] is not None and linked[0] == linked[1] and linked[0] in secondary
        errors = []
        if match:
            for p, f in zip(pair, truth, strict=True):
                star = f.sources[linked[0]]
                errors.append(dict(
                    flux=p.flux_adu / star.flux_rendered - 1, hfr=p.hfr_px / star.hfr_true_px - 1,
                    center=float(np.hypot(p.x - star.x, p.y - star.y)),
                ))
        records.append(dict(confirmed=match, truth_ids=linked, measurements=[asdict(p) for p in pair], errors=errors))
    return dict(
        first=len(secondary & detections[0]), second=len(secondary & detections[1]),
        both=len(secondary & detections[0] & detections[1]),
        unmatched=[len(x) - len(y) for x, y in zip(stages, matches, strict=True)],
        detections=[len(x) for x in stages],
        added=records,
    )


def trial(specification):
    inputs, truth = scene(**specification)
    stations = [model.measure(companions.Exposure.measure(data, bad)) for data, bad in inputs]
    previous = companions.compare(*(s.exposure for s in stations)).catalogues
    kind = specification["kind"]
    positive = specification["ratio"] > 0 and kind in ("doublet", "crowded")
    secondary = set(range(1, 12, 2)) if positive else set()
    outputs = {"radial_fit": _quality(previous, truth, secondary, [])}
    for name, averaged in (("radial_template", True), ("empirical_template", False)):
        additions, statuses = model.discover(*stations, truth[0].image.shape, averaged=averaged)
        merged = tuple(
            list(rows) + [
                dict(x=pair[station].x, y=pair[station].y, r=pair[station].radius,
                     hfr_px=pair[station].hfr_px, flux_adu=pair[station].flux_adu)
                for pair in additions
            ]
            for station, rows in enumerate(previous)
        )
        outputs[name] = dict(_quality(merged, truth, secondary, additions), decisions=statuses)
    return dict(
        **specification,
        input_science=[f.input_hashes() for f in truth],
        input_full=[sc.sha256_array(data) for data, _ in inputs],
        donors=[len(s.donors) for s in stations],
        positives=len(secondary), methods=outputs,
    )


def specifications(draw):
    if draw == "pilot":
        for radius in prior.RADII:
            for i, ratio in enumerate(RATIOS):
                yield dict(seed=1726473101, index=10 * radius + i, radius=radius,
                           ratio=ratio, distance=0.65, with_peers=True, kind="doublet")
        for i, kind in enumerate(("single", "absent", "crowded", "changing_shell"), start=100):
            yield dict(seed=1726473101, index=i, radius=26,
                       ratio=0 if kind == "absent" else 0.12, distance=0.65, with_peers=True, kind=kind)
        return
    seeds = prior.REPEAT if draw == "repeat" else FRESH_SEEDS
    if draw == "repeat":
        grid = list(enumerate(product(prior.RADII, prior.RATIOS, prior.DISTANCES)))
        grid = [(i, r, fraction, d) for i, (r, fraction, d) in grid if fraction in RATIOS and d in DISTANCES]
    else:
        grid = [(i, r, fraction, d) for i, (r, fraction, d) in enumerate(product(prior.RADII, RATIOS, DISTANCES))]
    for seed in seeds:
        for i, radius, fraction, distance in grid:
            for with_peers in (False, True) if draw == "repeat" else (True,):
                yield dict(seed=seed, index=i, radius=radius, ratio=fraction,
                           distance=distance, with_peers=with_peers, kind="doublet")
        if draw == "fresh":
            for i, kind in enumerate(("single", "absent", "crowded", "changing_shell"), start=401):
                for radius in prior.RADII:
                    yield dict(seed=seed, index=i * 10 + radius, radius=radius,
                               ratio=0 if kind == "absent" else 0.12, distance=0.65, with_peers=True, kind=kind)


def _summary(rows):
    results = dict(
        fields=len(rows), positives=sum(r["positives"] for r in rows),
        supported_peer_sets=sum(min(r["donors"]) >= 6 for r in rows),
    )
    for name in rows[0]["methods"]:
        a = [r["methods"][name] for r in rows]
        hypotheses = [q for r in a for q in r["added"]]
        errors = [e for q in hypotheses for e in q["errors"]]
        decisions = Counter()
        for r in a:
            decisions.update(r.get("decisions", {}))
        results[name] = dict(
            **{k: sum(r[k] for r in a) for k in ("first", "second", "both")},
            unmatched=[sum(r["unmatched"][i] for r in a) for i in (0, 1)],
            additions=len(hypotheses),
            confirmed=sum(q["confirmed"] for q in hypotheses),
            false_discoveries=sum(not q["confirmed"] for q in hypotheses),
            fields_with_false_discoveries=sum(any(not q["confirmed"] for q in r["added"]) for r in a),
            median_abs_error={
                k: float(np.median([abs(e[k]) for e in errors]))
                for k in ("flux", "hfr", "center")
            } if errors else {},
            decisions=dict(decisions),
        )
    return results


def run(output, draw):
    output.mkdir(parents=True, exist_ok=False)
    plans = list(specifications(draw))
    source_hashes = prior._sources()
    io.dump(output / "protocol.json", dict(
        draw=draw, dev_only=True, runtime_eligible=False, cases=len(plans), sources=source_hashes,
        seeds=sorted({p["seed"] for p in plans}),
    ))
    rows = []
    with (output / "cases.jsonl").open("x") as stream:
        for p in plans:
            row = trial(p)
            rows.append(row)
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=stream, flush=True)
    groups = {}
    for row in rows:
        key = f'{row["kind"]}:ratio={row["ratio"]}:peers={row["with_peers"]}'
        groups.setdefault(key, []).append(row)
    if prior._sources() != source_hashes:
        raise ValueError("Source changed during the experiment")
    io.dump(output / "summary.json", {k: _summary(v) for k, v in groups.items()})
    io.dump(output / "hashes.json", {k: io.sha(output / k) for k in ("cases.jsonl", "protocol.json", "summary.json")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--draw", choices=("pilot", "repeat", "fresh"), required=True)
    run(**vars(cli.parse_args()))
