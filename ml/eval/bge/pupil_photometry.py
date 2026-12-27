"""Compare paired photometry while holding the recovered centers fixed."""

from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path

from . import pupil_companions as pc


def paired_widths(catalogue, joint):
    """Use joint photometry only when both unique partners are already present.

    The empty-list supplement emits isolated, mutually supported pairs in
    adjacent slots. Recheck both against the complete measured catalogue.
    Never change which stars are detected or which positions are linked.
    """
    isolated = pc.supplement([], joint)
    out = list(catalogue)
    for a, b in zip(isolated[::2], isolated[1::2], strict=True):
        matches = {}
        for q in (a, b):
            near = [
                i
                for i, p in enumerate(catalogue)
                if pc.separation(q, p) < 0.32 * max(q["r"], p["r"])
            ]
            if len(near) != 1:
                break
            i = near[0]
            p = catalogue[i]
            if pc.separation(p, q) > 1.5 or abs(q["r"] / p["r"] - 1) > 0.12:
                break
            matches[i] = q["hfr_px"]
        if len(matches) == 2:
            for i, width in matches.items():
                out[i] = dict(catalogue[i], hfr_px=width)
    return out


def measure(frame, label):
    a, b = [
        pc.study.measure(frame, label, fn)
        for fn in (pc.search.detect, pc.study.edges.detect)
    ]
    base = pc.supplement(a["raw"], b["raw"])
    revised = paired_widths(base, b["raw"])
    return {
        key: dict(raw=items, proposed=pc.shapes.audit(frame, items))
        for key, items in (("supplemented", base), ("paired", revised))
    }


def changes(baseline, revised):
    def accurate(entry):
        return {
            i
            for i, _, d, e in entry["proposed"]["width"]
            if d <= 1.5 and abs(e) <= 0.10
        }

    before, after = accurate(baseline), accurate(revised)
    changed = 0
    for a, b in zip(baseline["raw"], revised["raw"], strict=True):
        if a != dict(b, hfr_px=a["hfr_px"]):
            raise ValueError("Non-photometric change")
        changed += a["hfr_px"] != b["hfr_px"]
    return dict(changed=changed, improved=len(after - before), lost=len(before - after))


def trial(seed, index, radius, ratio, spacing):
    frames = list(pc.study.varied(seed, index, radius, ratio, spacing))
    results = [measure(f, "pair") for f in frames]
    row = dict(
        seed=seed,
        index=index,
        radius=radius,
        ratio=ratio,
        spacing=spacing,
        inputs=[f.input_hashes() for f in frames],
        changes=[changes(r["supplemented"], r["paired"]) for r in results],
    )
    for name in results[0]:
        a, b, c = [v[name] for v in results]
        row[name] = dict(
            first=pc.study.assess(a),
            repeat=pc.study.assess(b),
            second=pc.study.assess(c),
            static=pc.verified_change(a, b, False),
            growth=pc.verified_change(a, c, True),
        )
    return row


def control(label, frame):
    result = measure(frame, label)
    return dict(
        group=label,
        id=frame.id,
        inputs=frame.input_hashes(),
        **changes(result["supplemented"], result["paired"]),
    )


def run(out, replicate=False):
    start = 1726463101 if replicate else 1726462101
    seeds = list(range(start, start + 4))
    modules = (
        pc,
        pc.io,
        pc.study,
        pc.study.edges,
        pc.study.sc,
        pc.study.pm,
        pc.pairs,
        pc.metrics,
        pc.search,
        pc.shapes,
        pc.shapes.nc,
        pc.shapes.st,
    )
    paths = [Path(__file__)] + [Path(m.__file__) for m in modules]

    def sources():
        return {p.name: pc.io.sha(p) for p in paths}

    out.mkdir(exist_ok=False, parents=True)
    protocol = dict(
        dev_only=True,
        runtime_eligible=False,
        seeds=seeds,
        repeat=replicate,
        radii=pc.pairs.RADII,
        ratios=pc.pairs.RATIOS,
        distances=pc.DISTANCES,
        sources=sources(),
    )
    pc.io.dump(out / "protocol.json", protocol)
    with (out / "scenes.jsonl").open("x") as stream:
        for s in seeds:
            grid = product(pc.pairs.RADII, pc.pairs.RATIOS, pc.DISTANCES)
            for i, args in enumerate(grid):
                print(
                    json.dumps(trial(s, i, *args), allow_nan=False),
                    file=stream,
                    flush=True,
                )
    with (out / "controls.jsonl").open("x") as stream:
        for label, frame in pc.shapes.trials(replicate):
            print(
                json.dumps(control(label, frame), allow_nan=False),
                file=stream,
                flush=True,
            )
    if sources() != protocol["sources"]:
        raise ValueError("Code changed during study")
    pc.io.dump(
        out / "hashes.json",
        {
            name: pc.io.sha(out / name)
            for name in ("protocol.json", "scenes.jsonl", "controls.jsonl")
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--replicate", action="store_true")
    run(**vars(cli.parse_args()))
