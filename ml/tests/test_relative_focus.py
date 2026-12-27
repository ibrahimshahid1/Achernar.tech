"""Controls for the post-hoc log-width objective. No simulated field archive needed."""
import json
import math

import pytest

from ml.eval.bge import relative_focus as refit


@pytest.mark.parametrize("a,b,strict,fallback", [
    (None, None, None, None), (None, 10004, None, None), (9999, None, None, 9999),
    (10002, 10027, 10015, 10015), (10002, 10028, None, None), (9910, 9909, 9910, 9910),
])
def test_agreement_uses_one_acquisition_and_one_landing(a, b, strict, fallback):
    grid = refit.classic.grid(10000, 17, 50)
    receipt = dict(frame_count=51, frame_ids=list(range(51)), positions=grid, path=[10000])
    first = dict(best_position=a, frame_ids=receipt["frame_ids"])
    second = dict(best_position=b, frame_ids=receipt["frame_ids"])
    for allow, expected in ((False, strict), (True, fallback)):
        pick = refit.agreement(receipt, first, second, allow_symmetric=allow)
        assert pick["best_position"] == expected
        assert pick["frame_count"] == 51
        assert pick["path"][-1] == (expected if expected is not None else 10000)
        assert pick["travel"] == 1200 + abs(pick["path"][-1]-10400)
    with pytest.raises(ValueError, match="acquisitions"):
        refit.agreement(receipt, first, dict(second, frame_ids=list(reversed(second["frame_ids"]))))


def test_relative_objective_recovers_the_noiseless_curve_and_rejects_one_side():
    xs = refit.classic.grid(10000, 17, 50)
    widths = [dict(position=x, hfr=1.4*math.hypot(1., (x-10013.)/70.), star_count=3)
              for x in xs for _ in range(3)]
    r = refit.refit(widths)
    assert r["best_position"] == 10013
    assert r["a"] == pytest.approx(1.4, rel=1e-5)
    assert r["b"] == pytest.approx(70.)
    assert r["shift"] == pytest.approx(0., abs=.001)
    assert refit.refit(widths[:21])["best_position"] is None
    for w in widths:
        w["star_count"] = 0
    assert refit.refit(widths)["reason"] == "no_width"


def test_two_sided_diagnostic_allows_a_common_minimum_and_different_slopes():
    xs = refit.classic.grid(10000, 17, 50)

    def measured(left, right):
        return [dict(position=x, hfr=2.*math.hypot(1., (x-10011.)/(left if x < 10011 else right)),
                     star_count=3) for x in xs for _ in range(3)]

    for a, b in ((70., 95.), (95., 70.)):
        result = refit.refit(measured(a, b), two_sided=True)
        assert result["best_position"] == 10011
        assert result["b"] == pytest.approx(a, abs=.001)
        assert result["b_right"] == pytest.approx(b, abs=.001)
    assert refit.refit(measured(40., 110.), two_sided=True)["best_position"] is None
    with pytest.raises(ValueError, match="two flanks"):
        refit.refit(measured(60., 75.), regularized=True)
    constrained = refit.refit(measured(60., 75.), two_sided=True, regularized=True)
    assert 1. < constrained["b_right"]/constrained["b"] < 75./60.
    assert constrained["r_squared"] > .99
    equal = refit.refit(measured(70., 70.), two_sided=True, regularized=True)
    assert equal["best_position"] == 10011
    assert equal["r_squared"] == pytest.approx(1.)


def test_sensitivity_cut_applies_to_each_stream_and_uses_real_return_cost():
    xs = refit.classic.grid(10000, 17, 50)
    receipt = dict(positions=xs, frame_ids=list(range(51)), frame_count=51, path=[10000])
    fit = dict(best_position=9851, reason=None, shift=-12.5)
    a = refit.landing(receipt, fit, True)
    assert a["best_position"] == 9851 and a["travel"] == 1749
    b = refit.landing(receipt, dict(fit, shift=12.51), True)
    assert b["best_position"] is None and b["travel"] == 1600
    assert b["reason"] == "sensitive_to_objective"
    assert refit.paired.matched_grid(a, b)["best_position"] == 9851


def test_standalone_replay_rejects_duplicate_pixels_and_changed_mask_hash(tmp_path):
    key = "compact_gaussian_s3_coarse_p10000_e0"
    item = dict(frame_id=key, field="compact_gaussian", seed=3, stage="coarse",
                position=10000, exposure=0, hashes={"image": "same", "mask:bad": "old"},
                arms={"whole": dict(hfr=2., star_count=2)})
    cache = tmp_path/"frame-cache.jsonl"
    cache.write_text((json.dumps(item)+"\n")*2)
    with pytest.raises(ValueError, match="Duplicate"):
        refit.run(tmp_path, tmp_path, tmp_path/"out")
    cache.write_text(json.dumps(item)+"\n")
    record = dict(field=item["field"], seed=3, stage="coarse", positions=[10000], tracks=[],
                  frames=[dict(reason=None, hfr=2.)], rejected={},
                  exposures=[dict(frame_id=key, hashes={"image": "same", "mask:bad": "other"})])
    (tmp_path/"stages.jsonl").write_text(json.dumps(record)+"\n")
    with pytest.raises(ValueError, match="hash differs"):
        refit.run(tmp_path, tmp_path, tmp_path/"out")
    assert not (tmp_path/"out").exists()
