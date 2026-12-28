"""Replay mask-side proposal failures, then test orientation-matched scenes."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import json

import numpy as np

from . import glow_calibration, glow_motion, glow_pairs, glow_pupils, glow_recovery, glow_residual, glow_seed, glow_study
from . import metrics, profile_sweeps, pupil_edges, pupil_search, pupil_study, scenarios


FRESH = tuple(range(1828014701, 1828014709))


def _canonical(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


def replay(previous, stage):
    """Re-run an archived cohort with only the empty-proposal fallback enabled."""
    source = previous / ("partial-design" if stage == "design" else "validation")
    plan = json.loads((source / "protocol.json").read_text())
    receipt = json.loads((source / "summary.json").read_text())
    if (profile_sweeps.sha(source / "protocol.json") != receipt["protocol"]
            or profile_sweeps.sha(source / "rows.jsonl") != receipt["rows"]):
        raise RuntimeError("Previous run receipt does not match its rows")
    for name, digest in plan["sources"].items():
        if profile_sweeps.sha(Path(__file__).with_name(name)) != digest:
            raise RuntimeError(f"Previous method source differs: {name}")
    archived = [json.loads(x) for x in (source / "rows.jsonl").read_text().splitlines()]
    by_case = {(r["layout"], r["cohort"], r["mode"]): r for r in archived}
    with (patch.object(glow_recovery, "censored_rims", glow_seed.fallback),
          patch.object(glow_recovery, "recover", glow_seed.recover)):
        for seed in plan["seeds"]:
            for row in glow_recovery.trials(seed):
                first = by_case.pop((seed, row["cohort"], row["mode"]))
                for side in ("left_retained", "right_retained", "left_second", "right_second"):
                    if _canonical(row["arms"][side]) != first["arms"][side]:
                        raise RuntimeError("New planner changed the acquired fixed-side comparison")
                yield dict(orientation="archived", seed=seed, baseline=first, candidate=row)
    if by_case:
        raise RuntimeError("Incomplete archived replay")


def reflected_mask(mask, original_side):
    """Reflect the synthetic strip around its own fixed pupil's integer x axis."""
    yy, xx = np.nonzero(mask)
    if not len(xx):
        return mask
    if original_side not in ("left", "right"):
        raise ValueError("Expected synthetic left or right strip")
    axis = int(xx.min()) - 17 if original_side == "right" else int(xx.max()) + 17
    mirrored = 2 * axis - xx
    if mirrored.min() < 0 or mirrored.max() >= mask.shape[1]:
        raise ValueError("Synthetic mirrored strip falls outside detector")
    new = np.zeros_like(mask)
    new[yy, mirrored] = True
    return new


def mirrored(seed):
    """Acquire matched synthetic mask reflections on otherwise identical planes."""
    render = glow_pairs._render
    measure = glow_motion._catalogs
    original_side = "right" if seed % 2 else "left"
    other_side = "left" if original_side == "right" else "right"
    catalogs = {}
    rng = np.random.default_rng([seed, 34588])
    rng.uniform(3.7, 4.3)
    rng.uniform(1.15, 1.65, 2)
    rng.uniform(.85, 1.06)
    dx, dy = rng.uniform(42., 46.), rng.uniform(-6., 6.)
    apparent_shell_move = np.asarray([-dx, dy]) + rng.uniform(-.25, .25, 2) + [4.2, 0.]

    def memoized(frame, pattern):
        key = tuple(sorted(frame.input_hashes().items()))
        if key not in catalogs:
            catalogs[key] = measure(frame, pattern)
        return catalogs[key]

    def reflect(base, dither, radius_change, seeing, flux_scale, sky, mask, noise, present):
        return render(base, dither, radius_change, seeing, flux_scale, sky,
                      reflected_mask(mask, original_side), noise, present)

    native = {}
    for orientation, renderer in (("original", render), ("reflected", reflect)):
        def displaced_shell(base, dither, radius_change, seeing, flux_scale, sky, mask, noise, present):
            if present and radius_change != 0 and not np.any(dither):
                dither = apparent_shell_move
            return renderer(base, dither, radius_change, seeing, flux_scale, sky, mask, noise, present)

        def observations(variant, *, moving_only=False):
            with (patch.object(glow_pairs, "_render", variant),
                  patch.object(glow_motion, "_catalogs", memoized)):
                for r in glow_recovery.trials(seed):
                    if moving_only and r["cohort"] != "resizing_fixed_shells":
                        continue
                    yield dict(r, cohort="moving_offset_shells") if moving_only else r
                    if moving_only:
                        return

        baseline = [*observations(renderer), *observations(displaced_shell, moving_only=True)]
        with (patch.object(glow_recovery, "censored_rims", glow_seed.fallback),
              patch.object(glow_recovery, "recover", glow_seed.recover)):
            alternate = [*observations(renderer), *observations(displaced_shell, moving_only=True)]
        for old, new in zip(baseline, alternate, strict=True):
            name = new["cohort"], new["mode"]
            if orientation == "reflected":
                old["mask_side"] = new["mask_side"] = other_side
            pairs = {m: [entry["image"] for entry in new["arms"][m]["inputs"]] for m in ("left_retained", "right_retained")}
            for side in pairs:
                if _canonical(old["arms"][side]) != _canonical(new["arms"][side]):
                    raise RuntimeError("The fallback changed the fixed-side comparison on a fresh layout")
            if orientation == "original":
                native[name] = pairs
            elif pairs != native[name]:
                raise RuntimeError("Mirrored mask changed the observed underlying images")
            yield dict(orientation=orientation, seed=seed, baseline=old, candidate=new)


def summary(rows):
    arms = {}
    for stage in ("baseline", "candidate"):
        arms[stage] = glow_recovery.summary([r[stage] for r in rows])
    changes = Counter()
    for r in rows:
        before, after = r["baseline"], r["candidate"]
        a, b = before["arms"]["adaptive_retained"], after["arms"]["adaptive_retained"]
        label = f"{after['cohort']}/{after['mode']}/{after['mask_side']}"
        changes[label, "extra_planning_fit"] += b["planning_rim_fits"] - a["planning_rim_fits"]
        changes[label, "fallback_successful_proposal"] += int(any(p.get("seed") == "mask_normalized" for p in after["proposals"]))
        changes[label, "direction_changed"] += int(a["side"] != b["side"])
    return dict(arms=arms, change={f"{label}/{metric}": n for (label, metric), n in sorted(changes.items())})


def run(out, stage, previous):
    out.mkdir(parents=True, exist_ok=False)
    modules = (glow_calibration, glow_motion, glow_pairs, glow_pupils, glow_recovery, glow_residual, glow_seed,
               glow_study, metrics, profile_sweeps, pupil_edges, pupil_search, pupil_study, scenarios)
    paths = [Path(__file__), *(Path(m.__file__) for m in modules)]

    def hashes():
        return {p.name: profile_sweeps.sha(p) for p in paths}

    plan = dict(dev_only=True, runtime_eligible=False, stage=stage, sources=hashes(),
                previous=str(previous) if stage != "mirrored" else None, seeds=FRESH if stage == "mirrored" else None)
    profile_sweeps.dump(out / "protocol.json", plan)
    rows = []
    path = out / "rows.jsonl"
    with path.open("x") as stream:
        iterator = (r for seed in FRESH for r in mirrored(seed)) if stage == "mirrored" else replay(previous, stage)
        for r in iterator:
            rows.append(r)
            print(json.dumps(r, allow_nan=False), file=stream, flush=True)
            if r["candidate"]["cohort"] == ("moving_offset_shells" if stage == "mirrored" else "paired_alias"):
                print(f"{stage} layout {r['seed']} {r['orientation']} complete", flush=True)
    if hashes() != plan["sources"]:
        raise RuntimeError("Implementation changed during the study")
    report = dict(summary(rows), protocol=profile_sweeps.sha(out / "protocol.json"), rows=profile_sweeps.sha(path))
    profile_sweeps.dump(out / "summary.json", report)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--stage", choices=("design", "validation", "mirrored"), required=True)
    parser.add_argument("--previous", type=Path)
    args = parser.parse_args()
    if args.stage != "mirrored" and args.previous is None:
        parser.error("Archived replay needs --previous pointing to the glow recovery run")
    run(args.out, args.stage, args.previous)


if __name__ == "__main__":
    main()
