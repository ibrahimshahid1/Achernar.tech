"""Sharp finite-grid bounds on bad camera reports with incomplete annotations.

A frame has one true (unknown) sky, shared by all predictors and policies.
All counts are over production geometry. Nothing here supplies a predictor
or selects a cutoff. This is a post-hoc identifiability diagnostic.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_area_bounds as area
from ml.eval import coc_risk as risk
from ml.eval import coc_risk_inputs as inputs
from ml.train import coc_folds as folds


def outcomes(counts, support, predictions):
    """All jointly possible bad-report flags under every completion of one image.

    An image above the obstruction cutoff makes every report bad. Otherwise
    enumerate the possible total visible counts d. The real cloud count c
    runs from known cloud to d minus known clear. A report p/q is accurate
    if (4p-q)d <= 4qc <= (4p+q)d. Thus for any d the joint flag pattern
    changes only at the start or just beyond the end of a closed integer
    interval. No need to visit the other interior values of c.
    """
    gate = area.bounds(counts, support)["gate"]
    if (
        not 0 < len(predictions) <= 3
        or support > 512**2
        or any(
            type(p) is not int or type(q) is not int or not 0 <= p <= q <= 128**2 or not q
            for p, q in predictions
        )
    ):
        raise ValueError("Invalid camera estimates")
    clear, cloud, blocked = counts
    n = len(predictions)
    if gate == "high":
        return [(1,) * n]
    visible = np.arange(max(cloud + clear, (7 * support + 9) // 10), support - blocked + 1, dtype=np.int64)
    seen = np.zeros(1 << n, dtype=bool)
    if gate == "ambiguous":
        seen[-1] = True
    intervals = [
        (((4 * p - q) * visible + 4 * q - 1) // (4 * q), ((4 * p + q) * visible) // (4 * q))
        for p, q in predictions
    ]
    for candidate in [
        np.full_like(visible, cloud),
        *(lo for lo, _ in intervals),
        *(hi + 1 for _, hi in intervals),
    ]:
        valid = (candidate >= cloud) & (candidate <= visible - clear)
        code = np.zeros_like(visible)
        for j, (lo, hi) in enumerate(intervals):
            code += ((candidate < lo) | (candidate > hi)).astype(np.int64) << j
        seen |= np.bincount(code[valid], minlength=len(seen)) > 0
    return [tuple((code >> j) & 1 for j in range(n)) for code, enabled in enumerate(seen) if enabled]


def score(frames, arms):
    """Sharp bounds for each count and paired difference, summed across independent images."""
    n = len(arms)
    if not arms or arms[0] != "screen" or len(set(arms)) != n:
        raise ValueError("Missing reporting rule")
    totals = np.zeros((n, 7), dtype=np.int64)
    for possible, admitted in frames:
        flags = np.array(possible, dtype=np.int64)
        decisions = np.asarray([[int(k in choices) for k in arms] for choices in admitted])
        if (
            flags.ndim != 2
            or not len(flags)
            or flags.shape[1] != len(admitted)
            or not np.isin(flags, [0, 1]).all()
        ):
            raise ValueError("Incomplete outcomes")
        counts = flags @ decisions
        delta = counts[:, :1] - counts
        totals += np.column_stack(
            (
                decisions.sum(0),
                flags.min(0) @ decisions,
                (1 - flags.max(0)) @ decisions,
                counts.min(0),
                counts.max(0),
                delta.min(0),
                delta.max(0),
            )
        )
    return {
        k: dict(
            reports=n,
            certain_bad=b,
            certain_good=g,
            undecided=n - b - g,
            possible_bad=[lo, hi],
            screen_minus_arm=[dl, dh],
        )
        for k, (n, b, g, lo, hi, dl, dh) in zip(arms, totals.tolist(), strict=True)
    }


def collect(runs):
    manifest = runs / "reporting.json"
    raw = json.loads(manifest.read_bytes())
    path = runs / "reporting.jsonl"
    if (
        raw["runtime_eligible"] is not False
        or raw["final_test_used"] is not False
        or raw["source"] != sha256_file(Path(risk.__file__))
        or raw["scores"] != sha256_file(path)
    ):
        raise ValueError("Unverified screen")
    details = {}
    for row in map(json.loads, path.read_bytes().splitlines()):
        key = row["partition"], row["seed"], row["name"]
        if key in details:
            raise ValueError("Duplicate cloud report")
        details[key] = row
    groups = defaultdict(list)
    proofs = {}
    for seed in folds.SEEDS:
        apath = runs / f"area-{seed}.json"
        ref = json.loads(apath.read_bytes())
        original = inputs.single_run(runs, seed, None)
        if (
            ref["seed"] != seed
            or ref["source"] != sha256_file(Path(area.__file__))
            or ref["original"] != sha256_file(original)
            or ref["original"] != raw["input_hashes"][original.name]
        ):
            raise ValueError("Mismatched area and predictor sources")
        proofs[apath.name] = sha256_file(apath)
        observed = {r["name"]: r for part in ref["frames"].values() for r in part}
        for block in json.loads(original.read_bytes())["groups"]:
            part = "validation" if block["fold"] is None else "cv"
            for f in block["frames"]:
                name = f["name"]
                b = observed.pop(name)
                detail = details.pop((part, seed, name))
                measured = f["camera"]
                eligible = risk.predictors(measured) is not None
                if (
                    f["group"] != b["group"]
                    or f["group"] != detail["group"]
                    or detail["fold"] != block["fold"]
                    or eligible != ("base" in detail["keep"])
                    or (not eligible and detail["keep"])
                    or (measured is None) != (b["area"] is None)
                ):
                    raise ValueError("Producer eligibility changed")
                if measured is not None and (
                    measured["support"] * 16 != b["area"]["support"]
                    or measured["blocked"] / measured["support"] != b["area"]["model"]
                ):
                    raise ValueError("Producer area changed")
                p = None if not eligible else (measured["cloud"], measured["support"] - measured["blocked"])
                groups[part, name].append((b["area"], p, detail["keep"]))
        if observed:
            raise ValueError("Unused camera fields")
    if details or len(groups) != 795:
        raise ValueError("Incomplete reports")
    blocks = defaultdict(list)
    for (part, _), items in groups.items():
        a = items[0][0]
        if len(items) != len(folds.SEEDS) or any(
            (b is None) != (a is None)
            or (b is not None and (b["counts"] != a["counts"] or b["support"] != a["support"]))
            for b, _, _ in items
        ):
            raise ValueError("Training seeds must share their labels")
        predictions = [p for _, p, _ in items if p]
        if predictions:
            flags = outcomes(a["counts"], a["support"], predictions)
            blocks[part].append((flags, [keep for _, p, keep in items if p]))
    arms = ["screen", "base", *[k + "_matched" for k in risk.CONTROL]]
    result = {k: score(blocks[k], arms) for k in ("cv", "validation")}
    for part, summary in result.items():
        for arm, audit in summary.items():
            if raw["reports"][part]["arms"][arm]["reports"] != audit["reports"]:
                raise ValueError("Inconsistent reporting totals")
    return dict(
        runtime_eligible=False,
        final_test_used=False,
        source=sha256_file(Path(__file__)),
        screen=sha256_file(manifest),
        bounds=proofs,
        reports=result,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, required=True)
    runs = cli.parse_args().runs
    result = collect(runs)
    with (runs / "report-bounds.json").open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
