"""Offline paired deployment-free comparison on the development focus fields.

The stage mean is formed separately for each requested acquisition group.
Exposure pixels agree across arms at common keys. A different group can
select other tracks and therefore change its per-exposure measurements.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
from functools import lru_cache, partial
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from . import coarse_focus as policy, coarse_sweeps as scenes, profile_sweeps as profiles
from . import recovery_width, traditional_focus as conventional


# Shift the whole acquisition grid, including the nominal start, through
# one 50-step interval. The simulator's true optimum stays private to scoring.
PHASES = dict(zip((1726431601, 1726431619, 1726431637, 1726431651, 1726431661, 1726431679, 1726431697),
                  (-21, 14, 0, -7, 21, -14, 7), strict=True))
STRESS = {"pointed": {"response_power": 1.4}, "flat": {"response_power": 3.2}, "variable": {"variable": True}}
CROSSED = (1726431721, 1726431751, 1726431773)
SKEW = {"balanced": 0., "left": -.12, "right": .12}
MIXED_PHASES = dict(zip((1726431803, 1726431821, 1726431837, 1726431849, 1726431861, 1726431873, 1726431891),
                        (14, -7, 21, 0, -14, 7, -21), strict=True))
MIXED = {"variable_"+name: value for name, value in SKEW.items()}
DRAWN_PHASES = dict(zip((1726431917, 1726431937, 1726431953, 1726431971, 1726431979, 1726431991, 1726431997),
                        (-11, 5, -23, 18, -4, 12, -16), strict=True))
COHORTS = {"focus": scenes.SEEDS, "replication": scenes.REPLICATION_SEEDS, "phase": tuple(PHASES),
           **{name: tuple(PHASES) for name in STRESS},
           **{name: CROSSED for name in SKEW},
           **{name: tuple(MIXED_PHASES) for name in MIXED},
           "drawn": tuple(DRAWN_PHASES),
           "fresh": conventional.FRESH_SEEDS, "fourth": (1726431301, 1726431327, 1726431363),
           "fifth": (1726431401, 1726431431, 1726431463), "sixth": (1726431501, 1726431537, 1726431571)}
TARGETS = ("moffat_weak", "moffat_masked_crossing", "starless_masked_crossing")


def starts(seed):
    if seed in CROSSED:
        return tuple(d+p for p in (-17, 0, 17) for d in scenes.START_OFFSETS)
    shift = PHASES.get(seed, MIXED_PHASES.get(seed, DRAWN_PHASES.get(seed, 0)))
    return tuple(d + shift for d in scenes.START_OFFSETS)


def asymmetric_frame(field, seed, stage, position, exposure, *, skew, variable=False, response_power=2.):
    """Vary the simulated optics only. Hold position, layout and noise seeds fixed."""
    if field.offset is not None:
        sign = 1 if position >= profiles.START + field.offset else -1
        field = replace(field, slope_px_per_step=field.slope_px_per_step*(1+sign*skew))
    return scenes.render_frame(field, seed, stage, position, exposure, variable=variable,
                               response_power=response_power)


def drawn_optics(field, seed):
    """One optical response per simulated field, independent of observing conditions."""
    rng = np.random.default_rng([seed, list(scenes.FAMILIES).index(field.name), 3])
    return dict(skew=float(rng.uniform(-.15, .15)), response_power=float(rng.uniform(1.4, 3.2)))


def drawn_frame(field, seed, stage, position, exposure):
    return asymmetric_frame(field, seed, stage, position, exposure, variable=True,
                            **drawn_optics(field, seed))


def rendering(cohort):
    if cohort == "drawn":
        return dict(variable=True, optics={
            str(seed): {k: drawn_optics(f, seed) for k, f in scenes.FAMILIES.items()}
            for seed in DRAWN_PHASES})
    if cohort in MIXED:
        return dict(slope_skew=MIXED[cohort], variable=True)
    if cohort in SKEW:
        return dict(slope_skew=SKEW[cohort])
    return STRESS.get(cohort, {})


def renderer(cohort):
    if cohort == "drawn":
        return drawn_frame
    if cohort in MIXED:
        return partial(asymmetric_frame, skew=MIXED[cohort], variable=True)
    if cohort in SKEW:
        return partial(asymmetric_frame, skew=SKEW[cohort])
    return partial(scenes.render_frame, **STRESS.get(cohort, {}))


class Measurements:
    """Keep a bounded image cache and immutable per-acquisition records."""

    def __init__(self, stream, registered=False, raw_cache=None, *, render_frame=scenes.render_frame):
        self.render_frame = render_frame
        self.registered = registered
        self.raw_cache = raw_cache
        self.stream = stream
        self.groups = {}
        self.seconds = 0.
        self.render = lru_cache(maxsize=128)(self._render)

    def _render(self, field, seed, stage, position, repeat):
        ident = scenes.frame_key(field, seed, stage, position, repeat)
        path = None if self.raw_cache is None else self.raw_cache / f"{ident}.npz"
        if path is not None and path.is_file():
            # Optional, synthetic-only cache produced by coarse_sweeps.render_frame.
            with np.load(path, allow_pickle=False) as raw:
                frame = scenes.scenarios.Scenario(
                    id=ident, description=field, image=raw["image"], background=None, noise_std=None,
                    noise_std_sky=None, source_image=None, metadata={"saturation_adu": 16000.},
                    masks={k: raw[k] for k in raw.files if k != "image"})
        else:
            frame = self.render_frame(scenes.FAMILIES[field], seed, stage, position, repeat)
        return (frame.id, frame.image, dict(frame.masks, saturated=frame.image >= frame.metadata["saturation_adu"]),
                frame.input_hashes())

    def measure(self, field, seed, stage, positions):
        key = field, seed, stage, tuple(positions)
        if key not in self.groups:
            exposures = [self.render(field, seed, stage, x, i)
                         for x in positions for i in range(scenes.EXPOSURES)]
            start = perf_counter()
            result = recovery_width.measure_stage([e[1] for e in exposures], [e[2] for e in exposures],
                                                  registered=self.registered)
            elapsed = perf_counter() - start
            self.seconds += elapsed
            rows = [dict(frame_id=e[0], position=positions[i // scenes.EXPOSURES],
                         hfr=r["hfr"], star_count=r["star_count"])
                    for i, (r, e) in enumerate(zip(result["frames"], exposures, strict=True))]
            record = dict(field=field, seed=seed, stage=stage, positions=positions, elapsed_s=elapsed,
                          exposures=[dict(frame_id=e[0], hashes=e[3]) for e in exposures], **result)
            print(json.dumps(record, allow_nan=False), file=self.stream)
            self.groups[key] = rows
        return self.groups[key]


def _batch(binary, out, index, requests):
    for request in requests:
        policy._validate_request(request)
    manifest = out / f"requests-{index}.json"
    response = out / f"responses-{index}.json"
    profiles.dump(manifest, requests)
    env = dict(os.environ, ACHERNAR_FOCUS_EVAL_MANIFEST=str(manifest),
               ACHERNAR_FOCUS_EVAL_OUT=str(response))
    with (out / f"bridge-{index}.log").open("x") as log:
        subprocess.run([str(binary), "focus_eval_bridge", "--ignored", "--nocapture", "--test-threads=1"],
                       env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=120)
    replies = json.loads(response.read_text())
    for request, reply in zip(requests, replies, strict=True):
        policy._validate_reply(request, reply)
    return replies


class _Pending(Exception):
    pass


def staged_search(cases, observations, binary, out):
    """Batch *pending* calls, preserving the causal order of each search.

    Replay earlier inputs exactly when Rust replies arrive. No fresh stage
    can be acquired until the preceding measurements and fit are available.
    """
    results, requests, replies = {}, {}, {}
    for index in range(4):  # coarse, optional recovery, fine, then collect
        pending = []

        def bridge(req):
            rid = req["id"]
            if rid in replies:
                if req != requests[rid]:
                    raise ValueError("Prior measurements changed during staged replay")
                return replies[rid]
            pending.append(req)
            requests[rid] = req
            raise _Pending

        for ident, field, seed, start in cases:
            if ident in results:
                continue

            def measure(stage, positions):
                return observations.measure(field, seed, stage, positions)

            try:
                results[ident] = policy.run_search(start, measure, bridge, run_id=ident,
                                                  recover=True, sparse_recovery=True)
            except _Pending:
                pass
        if not pending:
            break
        if index == 3:
            raise ValueError("Exceeded the three-stage budget")
        replies.update({row["id"]: row for row in _batch(binary, out, index, pending)})
    if len(results) != len(cases):
        raise ValueError("Missing staged outcomes")
    return results


def _static(start, measure, schedules):
    results = {}
    for schedule in schedules:
        frame_cap = {"7x50": 21, "13x50": 42}.get(schedule, 63)
        cap = conventional.BUDGETS[frame_cap]
        result = conventional.run_conventional(start, measure, mode="best_guarded",
                                                schedule=schedule, exposure_cap=frame_cap, travel_cap=cap)
        results[schedule] = dict(result, travel_cap=cap)
    return results


def _score(result, p0):
    best = result["best_position"]
    error = None if p0 is None or best is None else best - p0
    if best is None:
        status = "failed"
    elif p0 is None:
        status = "false_starless"
    else:
        status = "accurate" if abs(error) <= 25 else "wrong_stellar"
    return dict(result, classification=status, error_steps=error)


def _summary(rows):
    summary = {}
    for name in rows[0]["arms"]:
        arm = [row["arms"][name] for row in rows]
        errors = [item["error_steps"] for item in arm if item["error_steps"] is not None]
        summary[name] = dict(n=len(arm), counts=dict(Counter(item["classification"] for item in arm)),
                             reasons=dict(Counter(item["reason"] for item in arm if item["reason"])),
                             within_12p5=sum(abs(e) <= 12.5 for e in errors),
                             within_25=sum(abs(e) <= 25 for e in errors),
                             position_error_steps=profiles.error_summary(errors), costs=scenes.cost_summary(arm))
    return summary


def run(output, binary, cohort, fields=TARGETS, *, registered=False, schedules=(), raw_cache=None):
    if raw_cache is not None and rendering(cohort):
        raise ValueError("Stress cohorts must render fresh pixels")
    binary = Path(binary).resolve(strict=True)
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    seeds = COHORTS[cohort]
    sources = (policy, scenes, profiles, conventional, recovery_width)
    hashes = {Path(m.__file__).name: profiles.sha(Path(m.__file__)) for m in sources}
    if hashes["coarse_focus.py"] != conventional.FINAL_POLICY:
        raise ValueError("Expected the final guarded development policy")
    profiles.dump(out / "protocol.json", dict(
        schema="recovery-width-dev-1", seeds=list(seeds), fields=list(fields),
        generator="coarse_sweeps.render_frame", offsets_by_seed={s: starts(s) for s in seeds},
        cohort=cohort, rendering=rendering(cohort),
        sources=hashes, runner=profiles.sha(Path(__file__)), rust_sha256=profiles.sha(binary),
        policy="sparse_recovery with final repeat veto", conventional=list(schedules),
        registered=registered, budgets=conventional.BUDGETS,
        acquisition="Width tracks fit separately within each requested image group",
        thresholds_steps=[12.5, 25], false_starless="Any accepted focus on a starless input"))
    cases = [(f"run_{index:03}", field, seed, profiles.START + offset)
             for index, (field, seed, offset) in enumerate(
                 (f, s, o) for s in seeds for f in fields for o in starts(s))]
    started = perf_counter()
    with (out / "stages.jsonl").open("x") as stream:
        observations = Measurements(stream, registered, raw_cache, render_frame=renderer(cohort))
        searches = staged_search(cases, observations, binary, out)
        rows = []
        for ident, field, seed, start in cases:
            staged = searches[ident]
            first = scenes.single_result(staged["coarse"], start, staged["requests"][0]["frames"])

            def measure(stage, positions):
                return observations.measure(field, seed, stage, positions)

            controls = _static(start, measure, schedules)
            bounded = conventional._station_receipt(staged, start, 63, 2100)
            # Scoring only, after all acquisitions and decisions.
            offset = scenes.FAMILIES[field].offset
            p0 = None if offset is None else profiles.START + offset
            arms = dict(single_50=scenes.grade(first, p0), staged=scenes.grade(staged, p0))
            arms["staged_63"] = _score(bounded, p0)
            arms.update({name: _score(value, p0) for name, value in controls.items()})
            rows.append(dict(id=ident, field=field, seed=seed, start_position=start,
                             offset=start-profiles.START, p0_true=p0, arms=arms))
    if any(profiles.sha(Path(m.__file__)) != hashes[Path(m.__file__).name] for m in sources):
        raise ValueError("Source changed during experiment")
    with (out / "sweeps.jsonl").open("x") as stream:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=stream)
    summary = dict(all=_summary(rows), wall_s=perf_counter()-started, measurement_s=observations.seconds,
                   measurement_groups=len(observations.groups),
                   by_field={f: _summary([r for r in rows if r["field"] == f]) for f in fields},
                   by_offset={o: _summary([r for r in rows if r["offset"] == o])
                              for o in sorted({r["offset"] for r in rows})})
    profiles.dump(out / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Fresh external directory")
    parser.add_argument("--fit-bridge", type=Path, required=True)
    parser.add_argument("--cohort", choices=COHORTS, required=True)
    parser.add_argument("--fields", nargs="+", choices=scenes.FAMILIES, default=TARGETS)
    parser.add_argument("--registered", action="store_true", help="Profile out common tracking jitter")
    parser.add_argument("--schedules", nargs="+", default=(),
                        choices=("7x50", "13x50", "17x50", "21x50", "expanding"))
    parser.add_argument("--raw-cache", type=Path, help="Optional synthetic image cache")
    args = parser.parse_args()
    result = run(args.output, args.fit_bridge, args.cohort, args.fields, registered=args.registered,
                 schedules=args.schedules, raw_cache=args.raw_cache)
    for field, stats in result["by_field"].items():
        print(field, {k: v["counts"] for k, v in stats.items()})


if __name__ == "__main__":
    main()
