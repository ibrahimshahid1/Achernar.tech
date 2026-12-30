"""Replay the frozen compact differential on prescheduled exploratory nights."""

from __future__ import annotations

import argparse
from pathlib import Path

from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval import coc_trex_alignment_pilot as pilot
from ml.eval import coc_trex_offset_nights as roster
from ml.eval import coc_trex_weak_differential as frozen
from ml.eval import coc_trex_weak_sky as weak


def run(root, prior, study, out):
    if out.exists():
        raise FileExistsError(out)
    _, _, provenance, _ = pilot.rows_for_run(prior, study)
    nights = []
    for (camera, day), entries in roster.index(root).items():
        item = dict(camera=camera, date=day.isoformat())
        unavailable = sum("unavailable" in entry for entry in entries.values())
        if unavailable:
            nights.append(dict(item, status="unavailable", missing_minutes=unavailable))
            continue
        station = provenance["stations"][camera]
        minutes, frames, _ = roster.load_night(root, entries, station)
        geometry, _ = pilot.load_geometry(
            prior / "trex/calibration", camera, [row for row, _ in frames.values()], station,
        )
        plates, times, _ = weak.stack_minutes(minutes, frames)
        evidence = frozen.study_camera(geometry, plates, times)
        nights.append(dict(item, status="evaluated", **evidence))
        print(camera, day, evidence["observed_preference_count"], flush=True)
    write_json(out, dict(
        exploratory=True, research_only=True, runtime_eligible=False, final_test_used=False, nights=nights,
        source=dict(code=sha256_file(__file__), algorithm=sha256_file(frozen.__file__),
                    offset_roster_code=sha256_file(roster.__file__), signed_roster=roster.ROSTER,
                    downloads=sha256_file(root / "downloads.json")),
        limits="Prescheduled station-date offsets. Six overlapping crossed-parity comparisons per available night. "
               "Perturbation results and motion preference are diagnostic and do not qualify a pair for deployment.",
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "prior", "study", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
