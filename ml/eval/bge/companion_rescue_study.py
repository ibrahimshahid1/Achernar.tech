"""Test the rescue selector on separate synthetic development layouts."""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path

from . import companion_rescue as rescue
from . import companion_study as study
from . import companions
from . import profile_sweeps as io
from . import pupil_companions as pc
from . import pupil_photometry as published

SEEDS = (1726472201, 1726472202)
RATIOS = (0.0, 0.12, 0.35, 1.0)
DISTANCES = (0.45, 0.65, 1.0)


def _evaluate(frames, catalogues, votes, secondaries, growing):
    images = [study._observations(f, rows, secondaries)[1] for f, rows in zip(frames, catalogues, strict=True)]
    pairs = [
        dict(raw=rows, proposed=pc.shapes.audit(f, rows))
        for f, rows in zip(frames, votes, strict=True)
    ]
    seen = [
        {q["id"] for q in image["measurements"] if q["secondary"] and q["center_px"] <= 1.5}
        for image in images
    ]
    return dict(
        image_quality=images,
        change=study._change(*pairs, frames, growing),
        secondary_availability=dict(
            both=len(seen[0] & seen[1]), first_only=len(seen[0] - seen[1]),
            second_only=len(seen[1] - seen[0]), neither=len(secondaries - seen[0] - seen[1]),
        ),
    )


def trial(key, frames, names):
    exposures = list(map(study._exposure, frames))
    secondaries = set(range(1, 12, 2)) if len(frames[0].sources) == 12 else set()
    results = {}
    for i, contrast in enumerate(names, start=1):
        a, b = exposures[0], exposures[i]
        pair = frames[0], frames[i]
        growing = contrast in ("growth", "dimming_growth") and bool(pair[0].sources)
        original = a.supplemented(), b.supplemented()
        legacy = tuple(published.paired_widths(rows, e.joint) for rows, e in zip(original, (a, b), strict=True))
        forced = companions.compare(a, b)
        selection = rescue.select(a, b, forced)
        results[contrast] = dict(
            methods=dict(
                supplemented=_evaluate(pair, original, original, secondaries, growing),
                published=_evaluate(pair, legacy, legacy, secondaries, growing),
                forced=_evaluate(pair, forced.catalogues, forced.votes(), secondaries, growing),
                rescue=_evaluate(pair, selection.catalogues, selection.votes, secondaries, growing),
            ),
            pair_decisions=forced.pairs,
            selection=dict(
                reason=selection.reason, supporting_pairs=selection.supporting_pairs,
                measured_pairs=selection.measured_pairs,
            ),
        )
    return dict(**key, inputs=[f.input_hashes() for f in frames], contrasts=results)


def summarize(rows):
    outcome = study.summary(rows)
    for contrast in study.CONTRASTS:
        for kind in sorted({r["kind"] for r in rows}):
            items = [r["contrasts"][contrast] for r in rows if r["kind"] == kind and contrast in r["contrasts"]]
            if not items:
                continue
            group = outcome[f"kind={kind}"][contrast]
            group["selection"] = dict(Counter(r["selection"]["reason"] for r in items))
            group["transitions"] = dict(Counter(
                f"{r['methods']['published']['change']['magnitude_verified']}→"
                f"{r['methods']['rescue']['change']['magnitude_verified']}"
                for r in items
            ))
            group["inaccurate_positive"] = {
                name: sum(
                    x["methods"][name]["change"]["correct"] - x["methods"][name]["change"]["magnitude_verified"]
                    for x in items
                )
                for name in items[0]["methods"]
            }
    return outcome


def run(output, archive=None):
    output.mkdir(parents=True, exist_ok=False)
    protocol = dict(
        research_only=True, runtime_eligible=False, seeds=None if archive else SEEDS,
        archive_sha256=io.sha(archive) if archive else None,
        radii=study.RADII, ratios=RATIOS, distances=DISTANCES, sources=study._sources(),
    )
    plans = []
    if archive:
        for r in json.loads(archive.read_text()):
            args = {k: r[k] for k in ("seed", "index", "radius", "ratio", "spacing")}
            key = dict(args, kind="historical", distance=args["spacing"])
            plans.append((key, args, ("static", "growth")))
    else:
        for seed in SEEDS:
            for i, (r, fraction, distance) in enumerate(product(study.RADII, RATIOS, DISTANCES)):
                key = dict(seed=seed, index=i, radius=r, ratio=fraction, distance=distance, kind="doublet")
                plans.append((key, key, study.CONTRASTS))
            for i, kind in enumerate(("blank", "shells", "changing_shells"), start=201):
                for r in study.RADII:
                    key = dict(seed=seed, index=i * 100 + r, radius=r, ratio=0.35, distance=0.65, kind=kind)
                    names = ("static",) if kind == "shells" else ("static", "growth")
                    plans.append((key, key, names))
    protocol["trials"] = len(plans)
    io.dump(output / "protocol.json", protocol)
    rows = []
    with (output / "cases.jsonl").open("x") as stream:
        for key, args, names in plans:
            frames = list(pc.study.varied(**args) if archive else study.images(**args, varied=True))
            row = trial(key, frames, names)
            rows.append(row)
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=stream, flush=True)
    if study._sources() != protocol["sources"]:
        raise ValueError("Source changed during the rescue study")
    io.dump(output / "summary.json", summarize(rows))
    io.dump(
        output / "hashes.json",
        {name: io.sha(output / name) for name in ("protocol.json", "cases.jsonl", "summary.json")},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--archive", type=Path)
    run(**vars(parser.parse_args()))
