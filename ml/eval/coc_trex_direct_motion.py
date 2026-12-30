"""Retrospective TREx differential motion check on individual science exposures."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval import coc_trex as trex, coc_trex_alignment_pilot as pilot
from ml.eval import coc_trex_offset_nights as roster, coc_trex_tracks_pilot as tracks
from ml.eval import coc_trex_weak_differential as field

LAGS = (336, 1200)
NEIGHBORS = ((0, 1), (0, -1), (1, 0), (-1, 0))
SHIFT = (-3, 2)


def grid(geometry, lag):
    """The inherited common support is eroded by at least four pixels."""
    points, poses = field.support(geometry, lag)
    for i, offset in enumerate(NEIGHBORS):
        poses[f"neighbor_{i}"] = poses["sidereal"] + offset
    return points, poses


def measure(early, late, refs, projection):
    """Hold both endpoints fixed and reverse which auxiliary minute cleans each."""
    tests = []
    for a, b in (refs, refs[::-1]):
        result = field.appearance((early - a, late - b), *projection)
        values = result["correlations"].copy()
        peak = values.pop("sidereal")
        tests.append(dict(preferred=result["sidereal_beats_all_comparators"],
                          correlation=peak, gap=peak-max(values.values())))
    return dict(both=all(test["preferred"] for test in tests), tests=tests)


def summarize(rows):
    results = {}
    controls = 0
    for lag in LAGS:
        trials = [row[lag] for row in rows]
        faults = {k: sum(t["controls"][k]["both"] for t in trials if "controls" in t)
                  for k in ("duplicate", "wrong_epoch", "shift")}
        controls += sum(faults.values())
        results[lag] = dict(
            pairs=len(trials), preferred=sum(t["observed"]["both"] for t in trials),
            max_jitter_s=max(abs(t["age_s"]-lag) for t in trials),
            median_min_gap=float(np.median([min(p["gap"] for p in t["observed"]["tests"]) for t in trials])),
            controls_each=sum("controls" in t for t in trials), false_preferences=faults,
        )
    both = sum(all(row[lag]["observed"]["both"] for lag in LAGS) for row in rows)
    return dict(lags=results, both_lags=both, control_votes=controls,
                both_after_controls=0 if controls else both)


def station(minutes, frames, geometry):
    def name(m, s):
        return minutes[m][s]

    def utc(key):
        return trex.utc(frames[key][0]["utc"])

    # Filter once per frame. Subtraction commutes with both Gaussian filters.
    def filtered(key):
        return field.difference(frames[key][1].astype(float), 0.)

    refs = [np.mean([filtered(name(m, s)) for s in range(trex.SLOTS)], axis=0) for m in (1, 3)]
    grids = {lag: grid(geometry, lag) for lag in LAGS}
    rows = []
    for slot in range(trex.SLOTS):
        now, short, long, _ = [name(*indices) for indices in roster.anchors(slot)]
        fields = {k: filtered(k) for k in (now, short, long)}
        row = {}
        for lag, prior, wrong in ((336, short, long), (1200, long, short)):
            age = (utc(now)-utc(prior)).total_seconds()
            if abs(age-lag) > 2*trex.MAX_SLOT_JITTER_SECONDS:
                raise ValueError("Unexpected epoch for direct comparison")
            early, late = fields[prior], fields[now]
            proj = grids[lag]
            trial = dict(age_s=age, observed=measure(early, late, refs, proj))
            if slot in pilot.CONTROL_SLOTS:
                trial["controls"] = dict(
                    duplicate=measure(early, early, refs, proj),
                    wrong_epoch=measure(fields[wrong], late, refs, proj),
                    shift=measure(early, np.roll(late, SHIFT, axis=(0, 1)), refs, proj),
                )
            row[lag] = trial
        rows.append(row)
    return dict(date=utc(name(0, 0)).date().isoformat(), **summarize(rows))


def run(prior, study, root, out, cohort):
    if out.exists():
        raise FileExistsError(out)
    nights = []

    def append(camera, minutes, frames, identity):
        geometry, _ = pilot.load_geometry(prior / "trex/calibration", camera,
                                          [r for r, _ in frames.values()], identity)
        result = station(minutes, frames, geometry)
        nights.append(dict(camera=camera, **result))
        print(camera, result["date"], result["both_lags"], result["control_votes"], flush=True)

    if cohort == "pilots":
        for camera in sorted(pilot.MAPS):
            append(camera, *tracks.native_roster(prior, study, camera=camera))
    else:
        stations = pilot.rows_for_run(prior, study)[2]["stations"]
        for (camera, day), entries in roster.index(root).items():
            if camera != cohort:
                continue
            if any("unavailable" in entry for entry in entries.values()):
                nights.append(dict(camera=camera, date=day.isoformat(), unavailable=True))
                continue
            minutes, frames, _ = roster.load_night(root, entries, stations[camera])
            append(camera, minutes, frames, stations[camera])

    write_json(out, dict(
        cohort=cohort, nights=nights, schedule=roster.ROSTER, inputs=sha256_file(root / "downloads.json"),
        source=sha256_file(__file__), differential=sha256_file(field.__file__),
        runtime_eligible=False, final_test_used=False, exploratory=True,
        limits="Nominal-lag motion preference only. Swapping the two shared references is a sensitivity "
               "check. Targets share sky, optics and auxiliary minutes. No registration or cloud labels.",
    ))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("prior", "study", "root", "out"):
        cli.add_argument("--"+key, type=Path, required=True)
    cli.add_argument("--cohort", required=True, choices=["pilots", *roster.PILOTS])
    run(**vars(cli.parse_args()))
