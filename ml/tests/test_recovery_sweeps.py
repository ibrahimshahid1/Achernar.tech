"""Budget, shared-capture and immutable staged replay checks."""
from __future__ import annotations

import pytest

from ml.eval.bge import recovery_compare as compare, recovery_sweeps as runner


def request(stage, center, step):
    positions = [center + k*step for k in range(-3, 4)]
    return dict(stage=stage, positions=positions,
                frame_ids=[f"{stage}-{pos}-{i}" for pos in positions for i in range(3)])


def failed_primary():
    first = request("coarse", 10000, 50)
    return dict(frame_ids=first["frame_ids"], frame_count=21,
                path=[10000, *first["positions"], 10000], travel=600,
                best_position=None, reason="no_coarse_bracket")


def alternative():
    return dict(requests=[request("coarse", 10000, 50), request("recovery", 10250, 50),
                          request("fine", 10200, 25)], best_position=10201, reason=None)


def test_successful_primary_never_inspects_the_retry():
    original = failed_primary()
    original.update(best_position=10000, reason=None)
    outcome = compare.hybrid(10000, original, None)
    assert outcome["used_primary"] and outcome["secondary_stages"] == []
    assert outcome["best_position"] == 10000
    assert outcome["travel"] == 600 and outcome["frame_count"] == 21


def test_retry_reuses_the_same_grid_but_charges_prior_return_and_new_exposures():
    out = compare.hybrid(10000, failed_primary(), alternative())
    assert not out["used_primary"] and out["best_position"] == 10201
    assert out["frame_count"] == len(set(out["frame_ids"])) == 63
    assert out["secondary_stages"][0] == dict(stage="coarse", reused=21, new=0)
    assert out["path"][:9] == failed_primary()["path"]
    assert out["path"][9:16] == alternative()["requests"][1]["positions"]
    assert out["path"][-1] == 10201
    assert out["travel"] == 600 + 400 + 275 + 150 + 74


@pytest.mark.parametrize("limits", [{"frame_cap": 41}, {"travel_cap": 1399}])
def test_no_retry_fit_when_a_safe_return_would_exhaust_budget(limits):
    proposed = alternative()
    del proposed["best_position"]  # late fit information cannot enter preflight
    out = compare.hybrid(10000, failed_primary(), proposed, **limits)
    assert out["best_position"] is None and out["reason"] == "budget_preflight"
    assert out["frame_count"] == 21 and out["travel"] == 600
    assert out["path"] == failed_primary()["path"]


def test_different_initial_images_or_duplicate_ids_are_rejected():
    proposed = alternative()
    proposed["requests"][0]["frame_ids"][0] = "replacement"
    with pytest.raises(ValueError, match="Initial sweep"):
        compare.hybrid(10000, failed_primary(), proposed)
    proposed = alternative()
    ids = proposed["requests"][1]["frame_ids"]
    ids[0] = ids[1]
    with pytest.raises(ValueError, match="repeated"):
        compare.hybrid(10000, failed_primary(), proposed)


def test_empty_stage_has_no_oracle_retry(monkeypatch, tmp_path):
    class Blank:
        @staticmethod
        def measure(field, seed, stage, positions):
            assert stage == "coarse"
            return [dict(frame_id=f"{stage}-{x}-{i}", position=x, hfr=None, star_count=0)
                    for x in positions for i in range(3)]

    def batch(binary, out, index, requests):
        assert index == 0 and len(requests) == 2
        assert all(r["samples"] == [] for r in requests)
        return [dict(id=r["id"], status="failed", reason="insufficient support",
                     positions=runner.scenes.grid(r["start_position"], r["step_size"]),
                     samples=0, best_position=None, best_hfr=None, fit=None,
                     config=dict(runner.policy._LIMITS, initial_step_size=r["step_size"]))
                for r in requests]

    monkeypatch.setattr(runner, "_batch", batch)
    cases = [("a", "unknown1", 3, 10000), ("b", "unknown2", 9, 10100)]
    runs = runner.staged_search(cases, Blank(), None, tmp_path)
    assert all(v["status"] == "failed" and v["travel"] == 600 for v in runs.values())


def test_new_stages_cannot_relabel_a_prior_exposure_as_a_fresh_measurement():
    proposed = alternative()
    proposed["requests"][2]["frame_ids"][0] = proposed["requests"][0]["frame_ids"][0]
    with pytest.raises(ValueError, match="Reused exposure"):
        compare.hybrid(10000, failed_primary(), proposed)


def test_audit_requires_complete_matched_hashes(tmp_path):
    empty = tmp_path / "no-images.jsonl"
    empty.write_text("")
    with pytest.raises(ValueError, match="Incomplete paired"):
        compare.audit_groups(empty, {}, ["missing"])


def test_same_grid_retry_keeps_existing_fit_without_repeating_return_move():
    from ml.eval.bge import recovery_static as fixed

    positions = list(range(9600, 10401, 50))
    first = dict(frame_ids=[f"{x}-{i}" for x in positions for i in range(3)], positions=positions,
                 frame_count=51, path=[10000, *positions, 10000], travel=1600, best_position=10000)
    retry = dict(first, path=[10000, *positions, 10010], travel=1590, best_position=10010)
    unchanged = fixed.same_grid_retry(first, retry)
    assert not unchanged["retry_used"] and unchanged["best_position"] == 10000
    outcome = fixed.same_grid_retry(dict(first, best_position=None), retry)
    assert outcome["retry_used"] and outcome["best_position"] == 10010
    assert outcome["travel"] == 1590 and outcome["frame_count"] == 51
    with pytest.raises(ValueError):
        fixed.same_grid_retry(first, dict(retry, frame_ids=retry["frame_ids"][::-1]))


def test_static_replay_reports_every_model_and_preserves_the_original_failures(tmp_path):
    import json

    from ml.eval.bge import recovery_static as fixed

    positions = list(range(9600, 10401, 50))
    images = [dict(frame_id=f"{x}-{i}") for x in positions for i in range(3)]
    measurements = [dict(hfr=(1.5**2 + (.01*(x-10010))**2)**.5, star_count=3)
                    for x in positions for _ in range(3)]
    observations = [dict(image, position=x, **data) for x, image, data in
                    zip([p for p in positions for _ in range(3)], images, measurements, strict=True)]
    missing = [dict(d, star_count=0, hfr=None) for d in observations]

    def run(rows, name):
        return fixed.conventional.run_conventional(
            10000, lambda stage, points: rows, schedule="17x50", mode=name,
            exposure_cap=63, travel_cap=2100,
        )

    record = dict(field="test", seed=1, offset=0, p0_true=10010)
    original = dict(record, arms={"static_17x50_" + name: run(missing, name)
                                  for name in fixed.conventional.MODES})
    locked = dict(record, arms={"17x50": run(observations, "best_guarded")})
    stage = dict(record, stage="coarse", positions=positions, exposures=images, frames=measurements)
    for filename, row in (("original", original), ("sweeps.jsonl", locked), ("stages.jsonl", stage)):
        (tmp_path / filename).write_text(json.dumps(row) + "\n")
    result = fixed.run(tmp_path, tmp_path / "original", tmp_path / "report")
    assert len(result["all"]) == 3 * len(fixed.conventional.MODES)
    for name in fixed.conventional.MODES:
        assert result["all"]["original_" + name]["counts"] == {"failed": 1}
        assert result["all"]["retry_" + name] == result["all"]["registered_" + name]
