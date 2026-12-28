"""Evaluate sparse native peer recovery and synthetic image subtraction."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from . import companion_study as previous
from . import companions
from . import empirical_pupils as peer
from . import empirical_study as empirical
from . import profile_sweeps as io
from . import scenarios as sc
from . import sparse_pupils as sparse

BUDGETS = (0, 1, 2, 3, 5)
FRESH_SEEDS = (1726474301, 1726474302)
RATIOS = (0.06, 0.12)
DISTANCES = (0.65, 1.0)


def _anchors(stations):
    bright = [[row for row in s.exposure.radial if row["snr"] >= 6] for s in stations]
    for i, j in companions._matches(*bright, 3.0).items():
        a = bright[0][i], bright[1][j]
        neighbors = any(
            2.5 < np.hypot(q["x"] - row["x"], q["y"] - row["y"]) < 1.92 * row["r"]
            for station, row in zip(stations, a, strict=True) for q in station.anchors
        )
        yield a, neighbors


def _science_targets(frames, secondaries):
    targets = []
    for f in frames:
        expected = [
            (f.sources[i].x, f.sources[i].y, f.sources[i].flux, f.sources[i].psf)
            for i in sorted(secondaries)
        ]
        target, _ = sc.add_stars(f.image.shape, expected)
        yy, xx = np.indices(f.image.shape)
        primaries = f.sources[:1] if len(f.sources) == 1 else f.sources[:12:2] if secondaries else f.sources
        apertures = [(np.hypot(xx - p.x, yy - p.y) <= 1.10 * p.psf["r_out_px"], p.flux_rendered) for p in primaries]
        targets.append((target, xx, yy, apertures))
    return targets


def _science_image(targets, measurements):
    records = []
    for station, (target, xx, yy, apertures) in enumerate(targets):
        removed = np.zeros_like(target)
        for pair in measurements:
            item = pair[station]
            q = item.candidate
            use = np.hypot(xx - q.x, yy - q.y) <= 1.26 * q.radius
            removed[use] += q.flux_adu * item.template.evaluate(xx[use], yy[use], (q.x, q.y), q.radius)
        residual = target - removed
        primary_apertures = [
            [abs(float(target[use].sum() / flux)), abs(float(residual[use].sum() / flux))]
            for use, flux in apertures
        ]
        records.append(dict(
            before=float(np.sum(target**2)), after=float(np.sum(residual**2)),
            outside=float(np.sum(removed[target == 0] ** 2)), primary_apertures=primary_apertures,
        ))
    return records


def trial(spec):
    inputs, frames = empirical.scene(**spec)
    start = perf_counter()
    stations = tuple(peer.measure(companions.Exposure.measure(a, b)) for a, b in inputs)
    prepare_seconds = perf_counter() - start
    baseline = companions.compare(*(s.exposure for s in stations)).catalogues
    truth_secondary = set(range(1, 12, 2)) if spec["ratio"] > 0 and spec["kind"] in ("doublet", "crowded") else set()
    anchors = []
    crowd = 0
    for rows, crowded in _anchors(stations):
        if crowded:
            crowd += 1
        else:
            anchors.append((rows, sparse._tracks(stations, rows)))
    result = dict(
        **spec, inputs=[f.input_hashes() for f in frames], positives=len(truth_secondary),
        donors=[len(s.donors) for s in stations], prepare_seconds=prepare_seconds,
        prior=empirical._quality(baseline, frames, truth_secondary, []),
        available_tracks=dict(Counter(len(tracks) for _, tracks in anchors)),
    )
    result["arms"] = {}
    targets = _science_targets(frames, truth_secondary)
    cache = {}
    for budget in BUDGETS:
        started = perf_counter()
        reasons = Counter(existing_neighbor=crowd)
        accepted = []
        accepted_tracks = []
        details = []
        calls = 0
        for i, (rows, tracks) in enumerate(anchors):
            key = i, 0 if budget == 0 else max(1, min(len(tracks), budget))
            if key not in cache:
                tick = perf_counter()
                answer = sparse.search(stations, rows, tracks, budget)
                cache[key] = answer, perf_counter() - tick
                calls += 1
            answer, elapsed = cache[key]
            details.append(dict(
                available=len(tracks), used=answer.donor_tracks, reason=answer.reason,
                angular_disagreement=answer.angular_disagreement, search_sec=elapsed,
            ))
            reasons[answer.reason] += 1
            if answer.measurements is not None:
                accepted.append(answer.measurements)
                accepted_tracks.append(answer.donor_tracks)
        seconds = perf_counter() - started
        proposals = [tuple(m.candidate for m in pair) for pair in accepted]
        combined = tuple(
            list(rows) + [asdict(pair[s]) for pair in proposals]
            for s, rows in enumerate(baseline)
        )
        images = _science_image(targets, accepted)
        quality = empirical._quality(combined, frames, truth_secondary, proposals)
        result["arms"][str(budget)] = dict(
            **quality, reasons=dict(reasons), peer_tracks=accepted_tracks, images=images,
            seconds=seconds, searches=calls, targets=details,
        )
    return result


def plans(draw):
    if draw == "pilot":
        for i, (radius, ratio) in enumerate(product(previous.RADII, RATIOS)):
            yield dict(seed=1726474201, index=301 + i, radius=radius, ratio=ratio, distance=0.65,
                       with_peers=False, kind="doublet")
        for i, kind in enumerate(("single", "absent", "crowded", "changing_shell")):
            yield dict(seed=1726474201, index=401 + i, radius=26, ratio=0 if kind == "absent" else 0.12,
                       distance=0.65, with_peers=False, kind=kind)
        return
    if draw == "repeat":
        for seed in previous.REPEAT:
            for i, (r, frac, d) in enumerate(product(previous.RADII, previous.RATIOS, previous.DISTANCES)):
                if frac in RATIOS and d in DISTANCES:
                    yield dict(seed=seed, index=i, radius=r, ratio=frac, distance=d, with_peers=False, kind="doublet")
        return
    for seed in FRESH_SEEDS:
        for i, (radius, ratio, distance) in enumerate(product(previous.RADII, RATIOS, DISTANCES)):
            yield dict(seed=seed, index=i, radius=radius, ratio=ratio, distance=distance,
                       with_peers=False, kind="doublet")
        for i, kind in enumerate(("single", "absent", "crowded", "changing_shell"), start=501):
            for radius in previous.RADII:
                yield dict(seed=seed, index=i * 10 + radius, radius=radius, ratio=0 if kind == "absent" else 0.12,
                           distance=0.65, with_peers=False, kind=kind)


def summarize(rows):
    result = dict(fields=len(rows), positives=sum(r["positives"] for r in rows))
    result["prior"] = {k: sum(r["prior"][k] for r in rows) for k in ("first", "second", "both")}
    tracks = Counter()
    for r in rows:
        tracks.update(r["available_tracks"])
    result["available_tracks"] = dict(tracks)
    result["mean_preparation_sec"] = float(np.mean([r["prepare_seconds"] for r in rows]))
    for b in BUDGETS:
        arms = [r["arms"][str(b)] for r in rows]
        accepted = [q for r in arms for q in r["added"]]
        reasons = Counter()
        for r in arms:
            reasons.update(r["reasons"])
        images = [im for r in arms for im in r["images"]]
        aperture = [q for im in images for q in im["primary_apertures"]]
        errors = [e for r in accepted for e in r["errors"]]
        before = sum(q["before"] for q in images)
        after = sum(q["after"] for q in images)
        result[str(b)] = dict(
            **{k: sum(r[k] for r in arms) for k in ("first", "second", "both")},
            accepted=len(accepted), confirmed=sum(r["confirmed"] for r in accepted),
            unconfirmed=sum(not r["confirmed"] for r in accepted), reasons=dict(reasons),
            accepted_by_donors=dict(Counter(d for r in arms for d in r["peer_tracks"])),
            accepted_abs_errors={k: float(np.median([abs(e[k]) for e in errors])) for k in ("flux", "hfr", "center")}
            if errors else {},
            mean_aperture_bias=[float(np.mean([q[i] for q in aperture])) for i in (0, 1)] if aperture else None,
            science_energy_before=before, science_energy_after=after,
            science_energy_fraction_remaining=after / before if before else None,
            fields_with_worse_image=sum(
                sum(q["after"] for q in row["images"]) > sum(q["before"] for q in row["images"]) for row in arms
            ),
            leakage_energy=sum(q["outside"] for q in images),
            mean_stage_sec=float(np.mean([r["seconds"] for r in arms])),
            mean_uncached_search_sec=float(np.mean([sum(t["search_sec"] for t in r["targets"]) for r in arms])),
            searches=sum(r["searches"] for r in arms),
        )
    return result


def run(output, draw):
    output.mkdir(parents=True, exist_ok=False)
    cases = list(plans(draw))
    sources = previous._sources()
    io.dump(output / "protocol.json", dict(
        draw=draw, dev_only=True, runtime_eligible=False, cases=len(cases),
        sources=sources, budgets=BUDGETS, seeds=sorted({q["seed"] for q in cases}),
    ))
    groups = {}
    with (output / "cases.jsonl").open("x") as stream:
        for spec in cases:
            row = trial(spec)
            key = f'{row["kind"]}:ratio={row["ratio"]}'
            groups.setdefault(key, []).append(row)
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=stream, flush=True)
    if previous._sources() != sources:
        raise ValueError("Source changed during the sparse donor experiment")
    io.dump(output / "summary.json", {k: summarize(v) for k, v in groups.items()})
    io.dump(output / "hashes.json", {k: io.sha(output / k) for k in ("protocol.json", "cases.jsonl", "summary.json")})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--draw", required=True, choices=("pilot", "repeat", "fresh"))
    run(**vars(cli.parse_args()))
