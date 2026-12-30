"""Join the frozen Gillam track evidence to the private temporal sensitivity replay."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

from ml.data_pipeline.public_common import sha256_file, write_json

TRACKS_SHA = "bf9c28d106ebf30cb99f4e38c7c4d0c586cdff252a94f7599ab1154f783f666b"
# The site-parameterized wrapper reproduces Gillam exactly except for its
# driver digest. coc_trex_track_sites.verify_gillam verifies that equality.
SITE_TRACKS_SHA = "a34e3a160acdc138ecfc277b5bc8a7c48d2ea8ad8f8a9561f6c659ea1ce5fc78"
REPLAY_SHA = "23fb28c857481ed9813511320fd0c23dc7900cc44dfceb2257ac7a6ff52075d8"
CAMERA = "gill_rgb-04"
TARGETS = 20
LAGS = (336, 1200)
SEEDS = {"17", "18", "19"}
CONTROLS = ("stationary", "reversed", "swapped_times", "shifted_interior", "shifted_full")


def checked(path, *digests):
    if sha256_file(path) not in digests:
        raise ValueError(f"Unexpected receipt hash for {path}")
    return json.loads(path.read_text())


def by_id(rows):
    indexed = {row["id"]: row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("Duplicate target ID")
    return indexed


def matched_track(track, rows, ages_tested):
    """Check the original target and history identities at both real lags."""
    if (not track["fixed_rim_both"] or not track["other_frozen_checks_clear_both"]
            or not track["measurements"]["sidereal"]["exact"]["supported"]
            or any(track["measurements"][control]["exact"]["supported"] for control in CONTROLS)):
        raise ValueError("Target is missing exact track evidence or passed a negative control")
    target, previous_near, previous_far, auxiliary = track["anchors"]
    target_age, age_near, age_far, auxiliary_age = track["ages_s"]
    if target_age != 0 or target != track["id"] or len(set(track["anchors"])) != 4:
        raise ValueError("Unexpected anchor IDs or target time")
    if not 1018.5 < auxiliary_age < 1021.5 or not auxiliary.startswith(CAMERA + "-"):
        raise ValueError("Unexpected auxiliary track anchor")
    for row, lag, prior, age, other_age in zip(
        rows, LAGS, (previous_near, previous_far), (age_near, age_far), (age_far, age_near), strict=True
    ):
        if (row["camera"] != CAMERA or row["id"] != target or row["previous_id"] != prior
                or row["age"] != age or abs(age - lag) > 1.5):
            raise ValueError(f"Track and replay disagree on the actual {lag} s history for {target}")
        if any(gate["diagnostic_route"] != "retrospective_probe_only"
               or gate["cloud_fraction"] != row["scores"]["current"] for gate in row["fallback"].values()):
            raise ValueError("The long-lag replay must preserve the offline current-only route")
        expected = len((set(ages_tested) | {other_age}) - {age})
        checks = row["equal_age_logit_checks"]
        if set(checks) != SEEDS or any(value != expected for value in checks.values()):
            raise ValueError("The no-age replay did not verify the crossed real ages")


def compare(rows, head, swapped):
    """Cross the near and far pixel inputs with their two actual elapsed times."""
    near, far = (row["scores"] for row in rows)
    near_at_near, near_at_far = near[head], near[swapped]
    far_at_near, far_at_far = far[swapped], far[head]
    values = (near_at_near, near_at_far, far_at_near, far_at_far)
    if any(value is None or not 0 <= value <= 1 for value in values):
        raise ValueError("Incomplete cloud fractions on the matched track targets")
    changes = dict(
        age_change_on_336_pixels=near_at_far - near_at_near,
        age_change_on_1200_pixels=far_at_far - far_at_near,
        pixel_change_at_336_age=far_at_near - near_at_near,
        pixel_change_at_1200_age=far_at_far - near_at_far,
        real_1200_minus_real_336=far_at_far - near_at_near,
    )
    return {name: delta * 100 for name, delta in changes.items()}


def summarize(rows):
    aggregates = {}
    for arm, contrast in rows[0]["changes_pp"].items():
        aggregates[arm] = {}
        for name in contrast:
            values = [row["changes_pp"][arm][name] for row in rows]
            absolute = [abs(value) for value in values]
            aggregates[arm][name] = dict(
                signed_median_pp=median(values), absolute_median_pp=median(absolute),
                absolute_range_pp=[min(absolute), max(absolute)], changed=sum(value != 0 for value in values),
            )
    return aggregates


def run(tracks, replay, out):
    if out.exists():
        raise FileExistsError(out)
    alignment, temporal = checked(tracks, TRACKS_SHA, SITE_TRACKS_SHA), checked(replay, REPLAY_SHA)
    if (alignment["camera"] != CAMERA or alignment["failed_controls"]
            or not alignment["research_only"] or not temporal["offline_only"] or temporal["labels_used"]
            or any(receipt["runtime_eligible"] or receipt["final_test_used"] for receipt in (alignment, temporal))
            or temporal["report"]["estimate"] is not None or alignment["independently_supported_targets"] != TARGETS):
        raise ValueError("Expected completed research receipts and no camera report")

    roster = by_id(alignment["rows"])
    histories = [by_id([row for row in temporal["rows"][str(lag)] if row["camera"] == CAMERA]) for lag in LAGS]
    if len(roster) != TARGETS or any(index.keys() != roster.keys() for index in histories):
        raise ValueError("Gillam target IDs differ between the track and replay rosters")

    rows = []
    for name, track in roster.items():
        paired = [index[name] for index in histories]
        matched_track(track, paired, temporal["noage"]["sweeps_seconds"])
        rows.append(dict(
            id=name, previous_ids={lag: row["previous_id"] for lag, row in zip(LAGS, paired, strict=True)},
            real_elapsed_seconds={lag: row["age"] for lag, row in zip(LAGS, paired, strict=True)},
            original_content_decisions={lag: row["content"] for lag, row in zip(LAGS, paired, strict=True)},
            exact_sidereal_tracks=track["measurements"]["sidereal"]["exact"]["tracks"],
            changes_pp=dict(
                frozen=compare(paired, "temporal", "temporal_swapped_age"),
                refit=compare(paired, "retrained_clock", "retrained_clock_swapped_age"),
                noage=compare(paired, "noage", "noage"),
            ),
        ))
    write_json(out, dict(
        offline_only=True, runtime_eligible=False, labels_used=False, final_test_used=False,
        camera=CAMERA, targets=len(rows), histories=len(rows) * len(LAGS), nominal_lags_seconds=LAGS,
        mask_radius=temporal["mask_radius"], original_camera_report=temporal["report"],
        receipts=dict(tracks=sha256_file(tracks), temporal=REPLAY_SHA), code=sha256_file(__file__),
        scope="One camera and date. The aligned sky motion evidence selects targets for retrospective, "
              "unlabeled model sensitivity measurements. The original reporting and history routes apply.",
        summary=summarize(rows), rows=rows,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("tracks", "replay", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    run(**vars(parser.parse_args()))
