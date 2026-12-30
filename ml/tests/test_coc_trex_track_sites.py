"""Check equality enforcement and the private-to-aggregate track export."""
from copy import deepcopy
import json

import pytest

from ml.eval import coc_trex_track_sites as sites


def check(tracks, supported):
    return {"stacked": {"tracks": tracks + 1, "supported": supported},
            "exact": {"tracks": tracks, "supported": supported}}


def receipt():
    return dict(
        camera=sites.tracks.CAMERA, targets=20, research_only=True, runtime_eligible=False, final_test_used=False,
        design_code=dict(pilot=sites.GILLAM_PILOT_SHA, tracks="frozen-algorithm"),
        failed_controls=[], independently_supported_targets=5,
        rows=[dict(
            id=f"PRIVATE-ID-{i}", anchors=["PRIVATE-ANCHOR"], fixed_rim_both=i < 5,
            other_frozen_checks_clear_both=i < 10,
            measurements={name: check(8, True) if name == "sidereal" and i < 12 else check(0, False)
                          for name in sites.HYPOTHESES},
        ) for i in range(20)],
    )


def test_gillam_only_accepts_changes_to_pilot_digest():
    original = receipt()
    reproduced = deepcopy(original)
    reproduced["design_code"]["pilot"] = sites.sha256_file(sites.tracks.__file__)
    sites.verify_gillam(original, reproduced)
    reproduced["rows"][0]["measurements"]["sidereal"]["exact"]["tracks"] -= 1
    with pytest.raises(ValueError, match="changed the frozen Gillam result"):
        sites.verify_gillam(original, reproduced)


def test_station_summary_preserves_intersection_and_has_no_capture_ids():
    aggregate = sites.summarize(receipt())
    assert aggregate["track_evidence"]["sidereal"]["exact"] == dict(
        supported=12, min_tracks=0, median_tracks=8, max_tracks=8)
    assert aggregate["fixed_rim_both"] == aggregate["optical_and_rim"] == 5
    assert aggregate["other_frozen_checks_clear_both"] == aggregate["optical_and_other_frozen_checks"] == 10
    assert aggregate["research_alignment_supported"] == 5
    assert all(token not in json.dumps(aggregate) for token in ("PRIVATE-ID", "PRIVATE-ANCHOR"))


def test_station_summary_rejects_missing_or_duplicate_target_ids():
    incomplete = receipt()
    incomplete["rows"][0]["id"] = incomplete["rows"][1]["id"]
    with pytest.raises(ValueError, match="complete private station study"):
        sites.summarize(incomplete)
