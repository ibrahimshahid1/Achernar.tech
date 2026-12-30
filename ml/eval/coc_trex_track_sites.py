"""Apply the frozen TREx track study to each pilot camera and aggregate counts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval import coc_trex as trex
from ml.eval import coc_trex_alignment_pilot as alignment
from ml.eval import coc_trex_tracks_pilot as tracks

GILLAM_SHA = "bf9c28d106ebf30cb99f4e38c7c4d0c586cdff252a94f7599ab1154f783f666b"
GILLAM_PILOT_SHA = "c61fb3b8276d44c6797d0a3386c7b00cfffb76b48f0b15a02212236fee9d647b"
HYPOTHESES = ("sidereal", *tracks.CONTROL_NAMES)


def verify_gillam(original, replay):
    """The site parameter must preserve every result beyond the new source hash."""
    if (original["camera"] != tracks.CAMERA or replay["camera"] != tracks.CAMERA
            or original["design_code"]["pilot"] != GILLAM_PILOT_SHA
            or replay["design_code"]["pilot"] != sha256_file(tracks.__file__)):
        raise ValueError("Unexpected Gillam receipt or driver")
    expected = dict(original, design_code=dict(original["design_code"], pilot=replay["design_code"]["pilot"]))
    if replay != expected:
        raise ValueError("The camera parameter changed the frozen Gillam result")


def summarize(receipt):
    rows = receipt["rows"]
    if (len(rows) != trex.SLOTS or receipt["targets"] != len(rows)
            or len({row["id"] for row in rows}) != len(rows)
            or not receipt["research_only"] or receipt["runtime_eligible"] or receipt["final_test_used"]):
        raise ValueError("Expected the complete private station study")
    evidence = {}
    for name in HYPOTHESES:
        items = [row["measurements"][name] for row in rows]
        evidence[name] = {}
        for level in ("stacked", "exact"):
            counts = [item[level]["tracks"] for item in items]
            evidence[name][level] = dict(
                supported=sum(item[level]["supported"] for item in items),
                min_tracks=min(counts), median_tracks=median(counts), max_tracks=max(counts),
            )
    exact = [row for row in rows if row["measurements"]["sidereal"]["exact"]["supported"]]
    return dict(
        targets=len(rows), track_evidence=evidence, failed_controls=receipt["failed_controls"],
        fixed_rim_both=sum(row["fixed_rim_both"] for row in rows),
        other_frozen_checks_clear_both=sum(row["other_frozen_checks_clear_both"] for row in rows),
        optical_and_rim=sum(row["fixed_rim_both"] for row in exact),
        optical_and_other_frozen_checks=sum(row["other_frozen_checks_clear_both"] for row in exact),
        optical_and_rim_and_other_frozen_checks=sum(
            row["fixed_rim_both"] and row["other_frozen_checks_clear_both"] for row in exact),
        research_alignment_supported=receipt["independently_supported_targets"],
    )


def run(prior, study, reference, gillam, out):
    if out.exists():
        raise FileExistsError(out)
    archived = json.loads(trex.checked(gillam, GILLAM_SHA))
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".trex-track-sites-", dir=out.parent) as temporary:
        stage = Path(temporary) / "results"
        stage.mkdir()
        summaries, receipts = {}, {}
        for camera in (tracks.CAMERA, *sorted(set(alignment.MAPS) - {tracks.CAMERA})):
            private = stage / f"{camera}.json"
            tracks.run(prior, study, reference, private, camera=camera)
            receipt = json.loads(private.read_text())
            if receipt["camera"] != camera or receipt["prior_alignment"] != tracks.ALIGNMENT_SHA:
                raise ValueError("Unexpected camera or alignment receipt")
            if camera == tracks.CAMERA:
                verify_gillam(archived, receipt)
            summaries[camera] = summarize(receipt)
            receipts[camera] = sha256_file(private)
        write_json(stage / "summary.json", dict(
            research_only=True, runtime_eligible=False, final_test_used=False,
            gillam_control="Exact equality to the archived result except the pilot wrapper source digest.",
            source_sha256=dict(alignment=tracks.ALIGNMENT_SHA, archived_gillam=GILLAM_SHA,
                               pilot=sha256_file(tracks.__file__), summary=sha256_file(__file__),
                               station_receipts=receipts),
            sites=summaries, total_targets=sum(r["targets"] for r in summaries.values()),
            limitations="A single site-night per camera, with overlapping stacks across targets. Each exact "
                        "exposure contributes to one parity stack. This study provides image alignment evidence.",
        ))
        stage.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior", "study", "reference", "gillam", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
