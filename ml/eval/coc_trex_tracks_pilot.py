"""Private IBR-126 Gillam follow-up with a pinned four-epoch roster and controls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval import coc_trex as trex, coc_trex_alignment as pairwise
from ml.eval import coc_trex_alignment_pilot as pilot, coc_trex_duplicates as native
from ml.eval import coc_trex_tracks as tracks

ALIGNMENT_SHA = "a4d1fb97a363ee35dec564e103db1729e8f7ddffb42dfb7d2456faefcb732640"
CAMERA = "gill_rgb-04"
MINUTES = (0, 1, 3, 14, 15, 20)
WINDOW = 5
CONTROL_SHIFT = (4, -3)
CONTROL_NAMES = ("stationary", "reversed", "swapped_times", "shifted_interior", "shifted_full")


def decompose(data, geometry, template):
    return pairwise.optical_points(np.asarray(data - template, dtype=np.float32), geometry.core)


def median_field(frames):
    return np.median(np.stack(frames), axis=0).astype(np.float32)


def structure(field):
    return ndimage.gaussian_filter(field, .8) - ndimage.gaussian_filter(field, 2.5)


def translate(field, interior_only):
    moved = ndimage.shift(field, CONTROL_SHIFT, order=1, mode="nearest", prefilter=False)
    return np.where(pairwise.R <= pairwise.RADIUS + 1, moved, field) if interior_only else moved


def native_roster(prior, study, *, camera=CAMERA):
    (pilot_root, base), (matched_root, more), provenance, _ = pilot.rows_for_run(prior, study)
    minutes = {}
    frames = {}
    for lookup, directory in ((more, matched_root), (base, pilot_root)):
        for name, row in lookup.items():
            if row["camera"] != camera:
                continue
            utc = trex.utc(row["utc"])
            slot = trex.nominal_slot(utc)
            minute = utc.minute
            if utc.hour != 6 or minute not in MINUTES:
                continue
            roster = minutes.setdefault(minute, {})
            if slot in roster:
                original = frames[roster[slot]][0]
                if row["rgb_sha256"] != original["rgb_sha256"] or row["utc"] != original["utc"]:
                    raise ValueError("Shared original and matched frames disagree")
                continue
            roster[slot] = name
            frames[name] = row, native.luma(native.native_frame(directory, row))
    if set(minutes) != set(MINUTES) or any(set(r) != set(range(trex.SLOTS)) for r in minutes.values()):
        raise ValueError("Unexpected incomplete minute")
    return minutes, frames, provenance["stations"][camera]


def catalogs(row, minutes, frames, template, geometry, attack=None):
    utc = trex.utc(frames[row][0]["utc"])
    anchor_slot = trex.nominal_slot(utc)
    exact = frames[row][1]
    levels = []
    for parity in (0, 1):
        subset = [
            frames[name][1] for slot, name in minutes[utc.minute].items()
            if slot % 2 == parity and abs(slot - anchor_slot) <= WINDOW
        ]
        if len(subset) < 3:
            raise ValueError("Too few independent native exposures at anchor")
        stack = median_field(subset)
        levels.append(decompose(stack if attack is None else translate(stack, attack), geometry, template[parity]))
    levels.append(decompose(exact if attack is None else translate(exact, attack), geometry, template[2]))
    return levels


def run(prior, study, reference, out, *, camera=CAMERA):
    if out.exists():
        raise FileExistsError(out)
    first = json.loads(trex.checked(reference, ALIGNMENT_SHA))
    if first["runtime_eligible"] or not first["research_only"] or first["final_test_used"]:
        raise ValueError("Expected frozen research alignment receipt")
    roster = {lag: {r["id"]: r for r in first["rows"][str(lag)] if r["camera"] == camera}
              for lag in (336, 1200)}
    if (len(roster[336]) != trex.SLOTS or roster[336].keys() != roster[1200].keys()):
        raise ValueError("Expected the same 20 station targets at both lags")
    minutes, frames, station = native_roster(prior, study, camera=camera)
    geometry, calibration = pilot.load_geometry(prior / "trex/calibration", camera,
                                                [row for row, _ in frames.values()], station)
    template = []
    for parity in (0, 1, None):
        minute_plates = []
        for index in MINUTES:
            fields = [frames[name][1] for slot, name in minutes[index].items()
                      if parity is None or slot % 2 == parity]
            minute_plates.append(structure(median_field(fields)))
        template.append(median_field(minute_plates))

    result = []
    for slot in range(trex.SLOTS):
        name = minutes[20][slot]
        nearby, earlier = roster[336][name], roster[1200][name]
        anchor = [name, nearby["previous_id"], earlier["previous_id"], minutes[3][slot]]
        target_time = trex.utc(frames[name][0]["utc"])
        ages = [(target_time - trex.utc(frames[key][0]["utc"])).total_seconds() for key in anchor]
        if ages[1:3] != [nearby["age_s"], earlier["age_s"]] or not 1018.5 < ages[3] < 1021.5:
            raise ValueError("Changed matched capture or auxiliary acquisition time")
        columns = [catalogs(key, minutes, frames, template, geometry) for key in anchor]
        even, odd, exact = tuple(zip(*columns, strict=True))
        checks = dict(
            sidereal=tracks.measure(geometry, even, odd, exact, ages),
            stationary=tracks.measure(geometry, even, odd, exact, [0.] * 4, stationary=True),
            reversed=tracks.measure(geometry, even, odd, exact, [-age for age in ages]),
            swapped_times=tracks.measure(geometry, even, odd, exact, [0., ages[2], ages[1], ages[3]]),
        )
        for kind, column, interior in (("shifted_interior", 1, True), ("shifted_full", 2, False)):
            perturbed = columns.copy()
            perturbed[column] = catalogs(anchor[column], minutes, frames, template, geometry, attack=interior)
            checks[kind] = tracks.measure(geometry, *tuple(zip(*perturbed, strict=True)), ages)
        fixed = all(pair["rim"]["shift_yx"] is not None and
                    np.linalg.norm(pair["rim"]["shift_yx"]) <= pairwise.MAX_ZERO_SHIFT for pair in (nearby, earlier))
        result.append(dict(id=name, anchors=anchor, ages_s=ages, measurements=checks, fixed_rim_both=fixed,
                           other_frozen_checks_clear_both=all(pilot.available(pair["frozen"])
                                                              for pair in (nearby, earlier))))

    summary = {}
    for name in ("sidereal", *CONTROL_NAMES):
        findings = [r["measurements"][name] for r in result]
        summary[name] = dict(
            supported_on_stacks=sum(r["stacked"]["supported"] for r in findings),
            supported_on_individual_exposures=sum(r["exact"]["supported"] for r in findings),
            max_tracks_on_stacks=max(r["stacked"]["tracks"] for r in findings),
            max_tracks_on_individual_exposures=max(r["exact"]["tracks"] for r in findings),
        )
    failed_controls = [name for name in CONTROL_NAMES if name != "stationary"
                       and summary[name]["supported_on_individual_exposures"]]
    independently_supported = [r for r in result if r["measurements"]["sidereal"]["exact"]["supported"]
                               and r["fixed_rim_both"] and r["other_frozen_checks_clear_both"]]
    write_json(out, dict(
        research_only=True, runtime_eligible=False, final_test_used=False, camera=camera,
        prior_alignment=ALIGNMENT_SHA, design_code={"tracks": sha256_file(tracks.__file__), "pilot": sha256_file(__file__)},
        calibration=calibration, targets=len(result), results=summary, failed_controls=failed_controls,
        independently_supported_targets=len(independently_supported) if not failed_controls else 0,
        fixed_rim_supported_targets=sum(r["fixed_rim_both"] for r in result),
        other_frozen_checks_clear_targets=sum(r["other_frozen_checks_clear_both"] for r in result),
        limits="One date and camera. Stacks overlap across targets. Individual source exposures are also used "
               "in one stack group, so the exact check measures support on those images, not independent "
               "out-of-sample validation. No star catalog, cloud truth, or camera approval.",
        rows=result,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("prior", "study", "reference", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    run(**vars(parser.parse_args()))
