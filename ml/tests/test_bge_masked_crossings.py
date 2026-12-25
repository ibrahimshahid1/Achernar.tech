"""Truth checks for the opt-in compact-source mask experiment."""
import argparse
from itertools import islice

import numpy as np
import pytest

from ml.eval.bge import run_benchmark as benchmark
from ml.eval.bge import scenarios


NAME = "dev_z114_masked_crossing"


def test_masked_crossing_dev_only():
    assert NAME in scenarios.DEV_Z114_SETS and NAME not in scenarios.DEV_V2_SETS
    args = argparse.Namespace(split="holdout", scenarios=[NAME], holdout_only=False)
    with pytest.raises(SystemExit, match="experimental development"):
        benchmark.build_cases(args)


def test_crossings_hold_noise_and_truth_fixed_across_detector_treatments():
    frames = scenarios._masked_crossing_frames(26122586, NAME)
    names = set()
    for index in range(8):
        group = list(islice(frames, 6))
        assert len(group) == 6
        clean = group[0]
        for defect, empty, stars in zip(("clean", "junction", "diagonal"), group[::2], group[1::2], strict=True):
            names.update([empty.id, stars.id])
            bad = empty.combined_mask()
            assert empty.metadata["params"]["frame_index"] == index
            assert stars.metadata["params"]["defect"] == defect
            assert bool(bad.any()) == (defect != "clean")
            np.testing.assert_array_equal(bad, stars.combined_mask())
            np.testing.assert_array_equal(clean.image[~bad], empty.image[~bad])
            np.testing.assert_array_equal(group[1].image[~bad], stars.image[~bad])
            np.testing.assert_array_equal(clean.background, stars.background)
            np.testing.assert_allclose((stars.image - stars.source_image)[~bad],
                                       empty.image[~bad], rtol=0, atol=.0003)
            assert not empty.sources and len(stars.sources) == 10
            assert {(s.extra["ridge_offset_px"], s.flux) for s in stars.sources} == {
                (d, f) for d in (0, 6, 16, 32, 56) for f in (1800, 7200)}
            angle = stars.metadata["params"]["angle_rad"]
            for s in stars.sources:
                x, y = round(s.x), round(s.y)
                assert not bad[y-10:y+11, x-10:x+11].any()
                cross = (s.y - stars.height/2)*np.cos(angle) - (s.x - stars.width/2)*np.sin(angle)
                assert abs(cross) == pytest.approx(s.extra["ridge_offset_px"])
    assert len(names) == 48 and next(frames, None) is None


def test_recheck_recovers_sources_at_a_masked_junction_without_extra_focus_objects():
    """A bright star used to interrupt the wider ridge on this paired sky."""
    pytest.importorskip("sep")
    frames = scenarios._masked_crossing_frames(26122586, NAME)
    empty, stars = islice(frames, 2 * 6 + 2, 2 * 6 + 4)
    assert stars.metadata["params"]["defect"] == "junction"
    before, _ = benchmark.run_python(stars, "python_sep__n27g4")
    blank, _ = benchmark.run_python(empty, "python_sep__n28g4")
    after, _ = benchmark.run_python(stars, "python_sep__n28g4")
    assert before["star_gates_config_sha256"] == after["star_gates_config_sha256"]
    assert blank["n_accepted"] == 0
    for result in (blank, after):
        assert result["detection_ran"]
        assert result["metrics"]["detection"]["false_detections"] == 0
    old = before["metrics"]["hfr"]
    new = after["metrics"]["hfr"]
    assert set(old["matched_truth_ids"]) < set(new["matched_truth_ids"])
    assert new["n_unmatched_accepted"] == 0
    assert new["clean_mae_px"] <= old["clean_mae_px"]
