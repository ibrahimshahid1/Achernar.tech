"""Test signed post-seat offsets on immutable strict development landings."""

from __future__ import annotations

import argparse
from collections import defaultdict
from functools import lru_cache
from itertools import product
import json
from pathlib import Path

from . import backlash_study as study
from . import profile_sweeps as profiles
from . import reserve_focus_validation as validation

STRICT_DATA = "f3554191ed1a462a390bf089fcac9e4d8e986433a2040e115f2157b47a2bde18"
MAGNITUDES = (0, 1, 2, 5, 10)
RESIDUALS = tuple(sorted({sign * magnitude for sign in (-1, 1) for magnitude in MAGNITUDES}))
ARMS = (validation.BASELINE, validation.CANDIDATE)


def offset_key(steps):
    return f"{steps:+d}" if steps else "0"


@lru_cache(maxsize=96)
def scene_for(seed, field):
    return validation.case_scene(seed, field)


@lru_cache(maxsize=8192)
def render_pair(seed, field, arrival, applied):
    return validation.optical_pair(scene_for(seed, field), arrival, applied)


def grade(row, result):
    """Keep the committed target, selection outcome and delivery epoch fixed."""
    target = result["target"]
    old = result["optical"]
    scene = scene_for(row["seed"], row["field"])
    if target is None or scene.field.offset is None:
        if old is not None:
            raise ValueError("Undelivered or blank-focused visit has a scored optical exposure")
        return {offset_key(r): None for r in RESIDUALS}
    if old is None:
        raise ValueError("Accepted stellar visit lacks an archived optical exposure")
    arrival = result["elapsed_ms"]
    if old["mid_error"] != target - scene.true_at(old["midpoint_ms"]):
        raise ValueError("Archived loaded seat differs from its command")
    nominal = render_pair(row["seed"], row["field"], arrival, target)
    if nominal != old:
        raise ValueError("Zero-residual render differs from the authoritative pair")
    if any(not 0 <= target + r <= 50000 for r in RESIDUALS):
        raise ValueError("Post-seat sensitivity exceeds the modeled position bounds")
    return {
        offset_key(r): nominal if r == 0 else render_pair(row["seed"], row["field"], arrival, target + r)
        for r in RESIDUALS
    }


def passes(measurement):
    return measurement is not None and measurement["area_percent"] <= 5


def robust(samples, magnitude):
    """Require this same visit to pass every declared sample through magnitude."""
    return all(passes(samples[offset_key(r)]) for r in RESIDUALS if abs(r) <= magnitude)


def summarize_group(rows):
    totals = {}
    for arm in ARMS:
        visits = [row["arms"][arm] for row in rows]
        zero = [visit["samples"]["0"] for visit in visits]
        nominal = sum(passes(s) for s in zero)
        signed = {}
        for r in RESIDUALS:
            name = offset_key(r)
            samples = [v["samples"][name] for v in visits]
            signed[name] = dict(
                passes=sum(passes(s) for s in samples),
                nominal_pass_lost=sum(passes(a) and not passes(b) for a, b in zip(zero, samples, strict=True)),
                nominal_miss_passes=sum(a is not None and not passes(a) and passes(b) for a, b in zip(zero, samples, strict=True)),
                within25_but_over5=sum(
                    s is not None and abs(s["mid_error"]) <= 25 and not passes(s) for s in samples
                ),
            )
        envelope = {
            str(m): sum(robust(v["samples"], m) for v in visits)
            for m in MAGNITUDES
        }
        counts = list(envelope.values())
        if counts[0] != nominal or any(a < b for a, b in zip(counts, counts[1:])):
            raise ValueError("Sampled residual envelope is inconsistent")
        totals[arm] = dict(
            starts=len(visits), landed=sum(s is not None for s in zero), nominal_passes=nominal,
            signed=signed, all_samples_through=envelope,
        )
    original, candidate = ARMS
    paired = {}
    for m in MAGNITUDES:
        comparisons = [
            (robust(row["arms"][original]["samples"], m), robust(row["arms"][candidate]["samples"], m))
            for row in rows
        ]
        paired[str(m)] = dict(
            both=sum(a and b for a, b in comparisons),
            gained=sum(b and not a for a, b in comparisons),
            lost=sum(a and not b for a, b in comparisons),
        )
    return dict(arms=totals, paired_all_samples_through=paired)


def run(strict, output):
    summary_path = strict / "summary.json"
    old = json.loads(summary_path.read_bytes())
    records = strict / "validation.jsonl"
    if old["data_sha256"] != STRICT_DATA or profiles.sha(records) != STRICT_DATA:
        raise ValueError("Expected the authoritative strict 192-start validation records")
    if old["sources"] != validation.frozen_sources():
        raise ValueError("The matched sensor renderer differs from the strict validation")
    source_pair = old["source_pair"]
    if source_pair["assessment_source_sha256"] != source_pair["generation_source_sha256"]:
        raise ValueError("Strict validation source identity differs")
    expected = set(product(validation.SEEDS, study.sim.scenes.FAMILIES, validation.OFFSETS))
    output.mkdir()
    data = output / "tolerance.jsonl"
    design_path = output / "design.json"
    design = dict(
        dev_only=True, runtime_eligible=False, unit="synthetic motor step",
        residuals=RESIDUALS, envelope_magnitudes=MAGNITUDES,
        area_pass_pct=5, starts=len(expected), arms=ARMS,
        metric="Same visit passes every declared signed residual through the requested magnitude, including zero",
        inputs={str(records): STRICT_DATA, str(summary_path): profiles.sha(summary_path)},
        sources={**old["sources"], Path(__file__).name: profiles.sha(Path(__file__))},
    )
    profiles.dump(design_path, design)
    rows = defaultdict(list)
    accepted = {a: 0 for a in ARMS}
    with data.open("x") as stream:
        for row in study.json_lines(records):
            case = row["seed"], row["field"], row["offset"]
            if case not in expected:
                raise ValueError("Duplicate or unexpected strict visit")
            expected.remove(case)
            scored = dict(seed=case[0], field=case[1], offset=case[2], arms={})
            for arm in ARMS:
                result = row[arm]
                samples = grade(row, result)
                accepted[arm] += samples["0"] is not None
                scored["arms"][arm] = dict(
                    target=result["target"], arrival_ms=result["elapsed_ms"],
                    travel=result["travel"], exposures=result["exposures"], samples=samples,
                )
            rows[row["field"]].append(scored)
            print(json.dumps(scored, allow_nan=False, separators=(",", ":")), file=stream)
    if expected or profiles.sha(records) != STRICT_DATA or profiles.sha(Path(__file__)) != design["sources"][Path(__file__).name]:
        raise ValueError("Incomplete or changed strict input")
    stellar = [row for field, examples in rows.items() if study.sim.scenes.FAMILIES[field].offset is not None for row in examples]
    blank = [row for field, examples in rows.items() if study.sim.scenes.FAMILIES[field].offset is None for row in examples]
    aggregate = summarize_group(stellar)
    for arm in ARMS:
        check = old["summary"]["arms"][arm]
        if (aggregate["arms"][arm]["nominal_passes"], accepted[arm]) != (check["pass_area5"], check["landed"]):
            raise ValueError("Zero-residual strict aggregate differs")
    profiles.dump(output / "summary.json", dict(
        dev_only=True, runtime_eligible=False, design_sha256=profiles.sha(design_path),
        data_sha256=profiles.sha(data), exact_zero_renders=accepted,
        blanks=len(blank), blank_false_landings={a: sum(r["arms"][a]["target"] is not None for r in blank) for a in ARMS},
        aggregate=aggregate,
        by_field={field: summarize_group(examples) for field, examples in rows.items()
                  if study.sim.scenes.FAMILIES[field].offset is not None},
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("strict", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
