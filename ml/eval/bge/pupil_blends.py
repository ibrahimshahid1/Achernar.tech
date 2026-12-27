"""Test paired radial photometry on development doublets and shape controls.

Both methods see the exact same exposures. The two draws have disjoint
pair layouts, each rendered under fixed and varied optical assumptions.
The controls repeat the broad-pupil study, including artificial shells.
"""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from . import profile_sweeps as io
from . import pupil_edges as edges
from . import pupil_pairs as pairs
from . import pupil_search as search
from . import pupil_study as study
from . import python_methods as pm
from . import scenarios as sc

SPACINGS = (0.45, 0.55, 0.65, 0.80, 1.0, 1.4, 1.8, 3.0)
METHODS = {"radial": search.detect, "joint": edges.detect}


def varied(seed, index, radius, ratio, spacing):
    # Keep positions and angles paired with the fixed scene. Sample a
    # different PSF and sky once per *trio*, with new noise in each frame.
    template = next(pairs.images(seed, index, radius, ratio, spacing))
    rng = np.random.default_rng([seed, index, 899])
    obstruction = rng.uniform(0.22, 0.39)
    sigma = rng.uniform(0.9, 2.0)
    angle = rng.uniform(0, np.pi / 2)
    vanes = int(rng.choice([3, 4]))
    thickness = rng.uniform(0.007, 0.018)
    flux = rng.uniform(0.72, 1.20, pairs.PAIRS)
    noise = rng.uniform(8.0, 14.0)
    y, x = np.indices(template.image.shape, dtype=np.float32)
    dx, dy = rng.uniform(-0.3, 0.3, 2)
    sky = (1000 + (x - 330) * dx + (y - 220) * dy).astype(np.float32)
    params = dict(
        obstruction=obstruction,
        seeing=sigma,
        angle=angle,
        vanes=vanes,
        thickness=thickness,
        flux=flux.tolist(),
        noise=noise,
        tilt=[dx, dy],
    )
    for j, extra in enumerate([0, 0, 4]):
        psf = sc._pupil_psf(radius + extra, obstruction, sigma, vanes, thickness, angle)
        stars = [(s.x, s.y, s.flux * flux[i // 2], psf) for i, s in enumerate(template.sources)]
        frame = sc._v2_frame(
            f"dev_blend_{seed}_{index}_{j}",
            "Variable doublets",
            seed,
            3 * (100 + index) + j,
            sc.SPLIT_DEV,
            "dev_blend_grid",
            stars,
            params,
            template.width,
            template.height,
            sky=sky,
            sigma_adu=noise,
        )
        if any(
            s.saturated or min(s.x, s.y, frame.width - 1 - s.x, frame.height - 1 - s.y) < s.render_radius_px
            for s in frame.sources
        ):
            raise ValueError("Invalid varied doublet")
        yield frame


def measure(frame, label, detect):
    if frame.metadata.get("split", "dev") != sc.SPLIT_DEV:
        raise ValueError("Development inputs only")
    mask = pm.variant_unusable_mask(frame.image, frame.masks)
    before = perf_counter()
    raw, n = detect(frame.image, mask)
    elapsed = perf_counter() - before
    return dict(
        raw=raw,
        pre_field=n,
        proposed=study.audit(frame, raw),
        elapsed=elapsed,
        group=label,
        truth=sum(q.kind == "star" for q in frame.sources),
    )


def assess(frame):
    r = frame["proposed"]
    accurate = {j for _, j, d, e in r["width"] if d <= 1.5 and abs(e) <= 0.10}
    precise = sum({2 * i, 2 * i + 1} <= accurate for i in range(pairs.PAIRS))
    return dict(**pairs.scores(r), precise=precise)


def trial(seed, index, radius, ratio, spacing, jitter):
    generator = varied if jitter else pairs.images
    frames = list(generator(seed, index, radius, ratio, spacing))
    if len(frames) != 3 or any(len(f.sources) != 2 * pairs.PAIRS for f in frames):
        raise ValueError("Expected three complete doublet scenes")
    result = dict(
        seed=seed,
        index=index,
        radius=radius,
        ratio=ratio,
        spacing=spacing,
        jitter=jitter,
        inputs=[f.input_hashes() for f in frames],
    )
    for method, fn in METHODS.items():
        a, b, c = [measure(f, "pairs", fn) for f in frames]
        result[method] = dict(
            first=assess(a),
            repeat=assess(b),
            second=assess(c),
            static=pairs.compare(a, b, False),
            growth=pairs.compare(a, c, True),
        )
    return result


def summarize(rows):
    out = dict(scenes=len(rows), pairs=len(rows) * pairs.PAIRS)
    for method in METHODS:
        out[method] = {
            arm: {k: sum(row[method][arm][k] for row in rows) for k in rows[0][method][arm]}
            for arm in rows[0][method]
        }
    return out


def run(out, replicate=False, controls=False):
    out.mkdir(exist_ok=False, parents=True)
    start = 1726457101 if replicate else 1726456101
    seeds = list(range(start, start + 4))
    paths = [Path(__file__)] + [
        Path(m.__file__)
        for m in (sc, pm, study, search, edges, pairs, io, study.mt, study.nc, study.st, study.st.sky_support)
    ]

    def sources():
        return {p.name: io.sha(p) for p in paths}

    protocol = dict(
        sources=sources(),
        dev_only=True,
        runtime_eligible=False,
        controls=controls,
        replicate=replicate,
        seeds=None if controls else seeds,
        radii=pairs.RADII,
        ratios=pairs.RATIOS,
        spacings=SPACINGS,
    )
    io.dump(out / "protocol.json", protocol)
    rows = []
    with (out / "observations.jsonl").open("x") as stream:

        def record(row):
            rows.append(row)
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)

        if controls:
            for label, f in study.trials(replicate):
                record(
                    dict(
                        group=label,
                        name=f.id,
                        inputs=f.input_hashes(),
                        **{name: measure(f, label, fn) for name, fn in METHODS.items()},
                    )
                )
        else:
            for s in seeds:
                for i, (r, b, d) in enumerate(product(pairs.RADII, pairs.RATIOS, SPACINGS)):
                    for varied_psf in (False, True):
                        record(trial(s, i, r, b, d, varied_psf))
                print(s, len(rows), flush=True)
    if protocol["sources"] != sources():
        raise ValueError("Code changed during experiment")
    if len(rows) != (
        540 if controls else len(seeds) * len(pairs.RADII) * len(pairs.RATIOS) * len(SPACINGS) * 2
    ):
        raise ValueError("Incomplete contrast")
    if controls:
        totals = {name: study.summarize([row[name] for row in rows]) for name in METHODS}
    else:
        totals = {
            str(jitter): {
                str(d): summarize([r for r in rows if r["jitter"] == jitter and r["spacing"] == d])
                for d in SPACINGS
            }
            for jitter in (False, True)
        }
        totals["all"] = summarize(rows)
    io.dump(
        out / "summary.json",
        dict(
            results=totals,
            protocol=io.sha(out / "protocol.json"),
            observations=io.sha(out / "observations.jsonl"),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--replicate", action="store_true")
    parser.add_argument("--controls", action="store_true")
    run(**vars(parser.parse_args()))
