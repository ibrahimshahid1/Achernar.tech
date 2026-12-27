"""Development-only supplement for close, extended doublets.

Keep the conventional radial list in order. Add only an isolated pair or
its missing partner. These hypotheses have no live focus authority.
"""

from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np

from . import metrics
from . import profile_sweeps as io
from . import pupil_blends as study
from . import pupil_pairs as pairs
from . import pupil_search as search
from . import pupil_study as shapes

DISTANCES = (0.45, 0.65, 0.8, 1.0, 1.8, 3.0)


def separation(a, b):
    return np.hypot(a["x"] - b["x"], a["y"] - b["y"])


def supplement(radial, joint):
    """Keep every original row. Decline triples and ambiguous associations."""
    result = list(radial)
    neighbors = [
        [j for j, b in enumerate(joint) if i != j and separation(a, b) <= 1.27 * (a["r"] + b["r"])]
        for i, a in enumerate(joint)
    ]
    for i, links in enumerate(neighbors):
        if len(links) != 1:
            continue
        j = links[0]
        if j <= i or neighbors[j] != [i]:
            continue
        a, b = joint[i], joint[j]
        size = max(a["r"], b["r"])
        if (
            a["group"] != 2
            or b["group"] != 2
            or min(a["r"], b["r"]) < 0.9 * size
            or not 0.32 * size <= separation(a, b) <= 2 * size
        ):
            continue
        additions = []
        for q in (a, b):
            near = [p for p in result if separation(q, p) < 0.32 * max(q["r"], p["r"])]
            if not near:
                additions.append(q)
            elif len(near) > 1 or separation(q, near[0]) > 1.5 or abs(q["r"] / near[0]["r"] - 1) > 0.12:
                break
        else:
            result.extend(additions)
    return result


def verified_change(first, second, growing):
    """Score agreement and identity separately, strictly after the decision."""
    stats = pairs.compare(first, second, growing)
    a, b = first["raw"], second["raw"]
    result = search.change(a, b)
    shift = result["shift_px"]
    if shift is None:
        return dict(stats, verified=0, agreeing=0, uncertain=0)

    def xy(row):
        return [(p["x"], p["y"]) for p in row]

    pairs_xy = metrics.match_greedy(xy(a), xy(b), [3.0] * len(b))
    left, right = [
        {i: j for i, j, d, e in r["proposed"]["width"] if d <= 1.5 and abs(e) <= 0.10} for r in (first, second)
    ]
    agree = [(i, j) for i, j, _ in pairs_xy if abs((b[j]["hfr_px"] - a[i]["hfr_px"]) - shift) <= 0.75]
    if len(agree) != result["agreeing"]:
        raise ValueError("Inconsistent change vote")
    confirmed = sum(i in left and right.get(j) == left[i] for i, j in agree)
    return dict(
        stats,
        verified=int(stats["correct"] and confirmed == len(agree) and confirmed >= 3),
        agreeing=len(agree),
        uncertain=len(agree) - confirmed,
    )


def audit(frame, label):
    a, b = [study.measure(frame, label, fn) for fn in (search.detect, study.edges.detect)]
    combined = supplement(a["raw"], b["raw"])
    if combined[: len(a["raw"])] != a["raw"]:
        raise ValueError("The original measurement changed")
    return dict(radial=a, supplemented=dict(raw=combined, proposed=shapes.audit(frame, combined)))


def trial(seed, index, radius, ratio, spacing):
    frames = list(study.varied(seed, index, radius, ratio, spacing))
    results = [audit(f, "pair") for f in frames]
    row = dict(
        seed=seed,
        index=index,
        radius=radius,
        ratio=ratio,
        spacing=spacing,
        inputs=[f.input_hashes() for f in frames],
    )
    for name in results[0]:
        a, b, c = [v[name] for v in results]
        row[name] = dict(
            first=study.assess(a),
            repeat=study.assess(b),
            second=study.assess(c),
            static=verified_change(a, b, False),
            growth=verified_change(a, c, True),
        )
    return row


def control(label, frame):
    a, b = audit(frame, label).values()
    x, y = a["proposed"], b["proposed"]
    return dict(
        group=label,
        id=frame.id,
        inputs=frame.input_hashes(),
        original=x["n"],
        added=y["n"] - x["n"],
        extra=y["miss"] - x["miss"],
        lost=len(set(x["ids"]) - set(y["ids"])),
        accurate=sum(abs(e) <= 0.1 and d <= 1.5 and i >= x["n"] for i, _, d, e in y["width"]),
    )


def run(out, replicate=False):
    out.mkdir(exist_ok=False, parents=True)
    start = 1726461101 if replicate else 1726460101
    seeds = list(range(start, start + 4))
    modules = (
        io,
        study,
        study.edges,
        study.sc,
        study.pm,
        pairs,
        metrics,
        search,
        shapes,
        shapes.nc,
        shapes.st,
    )
    paths = [Path(__file__)] + [Path(m.__file__) for m in modules]

    def sources():
        return {p.name: io.sha(p) for p in paths}

    protocol = dict(
        dev_only=True,
        runtime_eligible=False,
        seeds=seeds,
        repeat=replicate,
        radii=pairs.RADII,
        ratios=pairs.RATIOS,
        distances=DISTANCES,
        sources=sources(),
    )
    io.dump(out / "protocol.json", protocol)

    def record(name, iterator):
        with (out / name).open("x") as stream:
            for row in iterator:
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)

    record(
        "scenes.jsonl",
        (
            trial(s, i, *args)
            for s in seeds
            for i, args in enumerate(product(pairs.RADII, pairs.RATIOS, DISTANCES))
        ),
    )
    record("controls.jsonl", (control(k, f) for k, f in shapes.trials(replicate)))
    if sources() != protocol["sources"]:
        raise ValueError("Code changed during study")
    io.dump(
        out / "hashes.json",
        {name: io.sha(out / name) for name in ("protocol.json", "scenes.jsonl", "controls.jsonl")},
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--replicate", action="store_true")
    run(**vars(cli.parse_args()))
