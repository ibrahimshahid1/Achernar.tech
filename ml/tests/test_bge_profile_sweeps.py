"""Checks for the offline synthetic focus sweep harness."""

from itertools import islice

import numpy as np
import pytest

from ml.eval.bge import profile_sweeps as sweeps


def test_tighter_positions_preserve_the_center_exposure_and_scale_thresholds():
    assert sweeps.position_grid(25) == tuple(range(9925, 10076, 25))
    with pytest.raises(ValueError):
        sweeps.position_grid(0)
    center = 3 * sweeps.EXPOSURES
    def hashes(step):
        frames = sweeps.generate(fields=sweeps.FIELDS[:1], step=step)
        return [f.input_hashes() for f in islice(frames, center, center + 3)]
    assert hashes(25) == hashes(50)
    rows = [dict(p0_true=10016, signed_error_steps=8, classification="converged")]
    assert sweeps.fit_summary(rows, 25)["focus_within_quarter_step"] == 0
    assert sweeps.fit_summary(rows, 50)["focus_within_quarter_step"] == 1


def test_repeated_frames_preserve_layout_and_flux_but_redraw_exposure():
    first, second = list(islice(sweeps.generate(), 2))
    assert first.metadata["split"] == second.metadata["split"] == "dev"
    assert first.metadata["position"] == second.metadata["position"] == sweeps.POSITIONS[0]
    assert first.metadata["p0_true"] == second.metadata["p0_true"] == sweeps.START + 16
    assert first.metadata["sequence"] == 0 and second.metadata["sequence"] == 1
    assert [star.flux for star in first.sources] == [star.flux for star in second.sources]
    assert first.input_hashes() != second.input_hashes()
    np.testing.assert_array_equal(first.background, second.background)


def test_integrated_fallback_preserves_accepted_membership():
    stars = [
        {"whole_px": 2., "profile": {"hfr_px": 1.5, "reason": None}},
        {"whole_px": 4., "profile": {"hfr_px": None, "reason": "model_mismatch"}},
    ]
    blind = sweeps.measured_arm(stars, "integrated_blind", [])
    fallback = sweeps.measured_arm(stars, "integrated_classical_fallback", [])
    assert blind == dict(hfr_px=1.5, star_count=1, refusals={"model_mismatch": 1}, fallback_stars=0)
    assert fallback == dict(hfr_px=2.75, star_count=2, refusals={"model_mismatch": 1}, fallback_stars=1)
    support = sweeps.measured_arm(stars, sweeps.SUPPORT_ARM, [])
    assert support == dict(hfr_px=2., star_count=1, refusals={"model_mismatch": 1}, fallback_stars=0)


def test_focus_requests_keep_repeats_and_exclude_only_missing_widths():
    frames = [dict(id=str(seq), field="test", sequence=seq, position=9850, p0_true=10016,
                   arms={"whole": dict(hfr_px=value, star_count=2 if value else 0, fallback_stars=0)})
              for seq, value in enumerate((2., 3., None))]
    requests, metadata = sweeps.focus_requests(frames)
    pooled = requests[0]
    assert pooled["id"] == "test:whole:pooled"
    assert pooled["samples"] == [dict(position=9850, hfr=2., star_count=2),
                                 dict(position=9850, hfr=3., star_count=2)]
    assert metadata[pooled["id"]]["n_valid_positions"] == 1
    assert metadata[pooled["id"]]["missing_frames"] == ["2"]
    assert requests[-1]["samples"] == []


def test_fit_results_preserve_starless_false_convergence_and_unsupported_runs():
    fitted = dict(status="converged", best_position=10000, best_hfr=2., fit={}, reason=None)
    unavailable = dict(status="failed", best_position=None, best_hfr=None, fit=None, reason="needs five")
    starless = sweeps.fit_outcome(dict(p0_true=None, n_valid_positions=7), fitted)
    assert starless["classification"] == "false_starless_fit" and starless["signed_error_steps"] is None
    assert sweeps.fit_outcome(dict(p0_true=10016, n_valid_positions=7), fitted)["signed_error_steps"] == -16
    failure = sweeps.fit_outcome(dict(p0_true=10016, n_valid_positions=4), unavailable)
    assert failure["classification"] == "insufficient_positions" and failure["signed_error_steps"] is None
