"""Measure overlapping pupils and repeat the measurement at a second defocus.

Compare the standalone geometry against an existing SEP sample even when
the latter contains no accepted stars. The truth is independent per pupil;
the scene is generated around a common *pair* midpoint. No command or
motion direction can be inferred from the rendered radius.
"""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from . import (
    metrics,
    profile_sweeps,
    pupil_search,
    pupil_study,
    scenarios,
    smooth_study,
)

RADII = (18, 26, 34)
RATIOS = (1.0, 0.35)
SPACINGS = (0.65, 1.0, 1.2, 1.4, 1.6, 1.8, 2.2, 3.0)
PAIRS = 6


def images(seed, index, radius, ratio, spacing):
    """The same positions, fluxes and optical axis across all three exposures."""
    rng = np.random.default_rng([seed, index, 316])
    vane = rng.uniform(0, np.pi / 2)
    points = []
    for i in range(PAIRS):
        x, y = np.array([110 + 220 * (i % 3), 110 + 220 * (i // 3)]) + rng.uniform(-0.5, 0.5, 2)
        theta = rng.uniform(0, 2 * np.pi)
        dx, dy = 0.5 * radius * spacing * np.array([np.cos(theta), np.sin(theta)])
        points.extend([(x - dx, y - dy, 460000.0), (x + dx, y + dy, 460000.0 * ratio)])
    for j, extra in enumerate([0, 0, 4]):
        psf = scenarios._pupil_psf(radius + extra, 0.30, 1.25, 4, 0.011, vane)
        frame = scenarios._v2_frame(
            f"dev_pair_{seed}_{index}_{j}",
            "Pupil pairs",
            seed,
            index * 3 + j,
            scenarios.SPLIT_DEV,
            "dev_pair_grid",
            [(*point, psf) for point in points],
            {},
            660,
            440,
        )
        if (
            frame.metadata["split"] != scenarios.SPLIT_DEV
            or len(frame.sources) != 2 * PAIRS
            or any(
                s.saturated
                or min(s.x, s.y, frame.width - 1 - s.x, frame.height - 1 - s.y)
                < s.to_json()["render_radius_px"]
                for s in frame.sources
            )
        ):
            raise ValueError("Invalid paired scene")
        yield frame


def scores(record):
    match = record["width"]
    accurate = {j for _, j, _, e in match if abs(e) <= 0.10}
    ids = {j for _, j, *_ in match}

    def both(which):
        return sum({2 * i, 2 * i + 1} <= which for i in range(PAIRS))

    return dict(
        matched=len(ids),
        secondary=sum(j % 2 for j in ids),
        unmatched=record["miss"],
        accurate=len(accurate),
        over20=sum(abs(z[3]) > 0.20 for z in match),
        both=both(ids),
        both_accurate=both(accurate),
        supported=int(len(ids) >= 3),
    )


def compare(first, second, growing):
    a, b = first["raw"], second["raw"]
    result = pupil_search.change(a, b)

    def xy(items):
        return [(p["x"], p["y"]) for p in items]

    matched = metrics.match_greedy(xy(a), xy(b), [3.0] * len(b))
    if len(matched) != result["matches"]:
        raise ValueError("Unexpected match rule")
    ids = [{i: j for i, j, *_ in r["proposed"]["width"]} for r in (first, second)]
    same = sum(i in ids[0] and ids[1].get(j) == ids[0][i] for i, j, _ in matched)
    shift = result["shift_px"]
    return dict(
        links=len(matched),
        unconfirmed=len(matched) - same,
        decline=int(shift is None),
        correct=int(shift is not None and growing and shift > 0),
        false=int(shift is not None and (not growing or shift <= 0)),
    )


def trial(seed, index, radius, ratio, spacing):
    frames = list(images(seed, index, radius, ratio, spacing))
    first, stationary, growing = [pupil_study.analyze("pair", f) for f in frames]
    _, _, _, result, _ = smooth_study.detection_trial(frames[0], 64, refit_noise=True)
    existing = pupil_study.audit(frames[0], result["measurement"]["accepted"] or [])
    return dict(
        seed=seed,
        radius=radius,
        ratio=ratio,
        spacing=spacing,
        inputs=[f.input_hashes() for f in frames],
        first=scores(first["proposed"]),
        existing=scores(existing),
        second=scores(growing["proposed"]),
        static=compare(first, stationary, False),
        growth=compare(first, growing, True),
    )


def summary(rows):
    out = dict(frames=len(rows), pairs=PAIRS * len(rows))
    for arm in ("existing", "first", "second", "static", "growth"):
        out[arm] = {k: sum(r[arm][k] for r in rows) for k in rows[0][arm]}
    return out


def run(out, replicate):
    out.mkdir(exist_ok=False, parents=True)
    start = 1726444001 if replicate else 1726443001
    seeds = list(range(start, start + 4))
    files = [Path(__file__)] + [
        Path(m.__file__)
        for m in (
            profile_sweeps,
            metrics,
            pupil_search,
            pupil_study,
            scenarios,
            smooth_study,
            smooth_study.sky_support,
            smooth_study.pm,
            smooth_study.integrated_profile,
        )
    ]

    def sources():
        return {p.name: profile_sweeps.sha(p) for p in files}

    protocol = dict(
        sources=sources(),
        seeds=seeds,
        radii=RADII,
        ratios=RATIOS,
        spacings=SPACINGS,
        dev_only=True,
        runtime_eligible=False,
    )
    profile_sweeps.dump(out / "protocol.json", protocol)
    rows = []
    with (out / "pairs.jsonl").open("x") as stream:
        for s in seeds:
            for i, (r, k, d) in enumerate(product(RADII, RATIOS, SPACINGS)):
                row = trial(s, i, r, k, d)
                rows.append(row)
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
            print(s, len(rows), flush=True)
    if protocol["sources"] != sources():
        raise ValueError("Code changed during experiment")
    result = dict(
        all=summary(rows),
        by_spacing={str(k): summary([q for q in rows if q["spacing"] == k]) for k in SPACINGS},
        protocol=profile_sweeps.sha(out / "protocol.json"),
        measurements=profile_sweeps.sha(out / "pairs.jsonl"),
    )
    profile_sweeps.dump(out / "summary.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--replicate", action="store_true")
    run(**vars(cli.parse_args()))
