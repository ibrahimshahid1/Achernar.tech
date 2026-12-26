"""Safety and causality of the offline focus planner, independent of scene truth."""
from __future__ import annotations

import json
import math
from statistics import median

import pytest

from ml.eval.bge import coarse_focus as search


def frames(stage, positions, target=10000):
    return [
        dict(position=x, frame_id=f"{stage}-{x}-{k}", star_count=5,
             hfr=math.hypot(1.5, .01 * (x - target)) + .01 * k)
        for x in positions for k in range(3)
    ]


def reply(request, best=None):
    """Deterministic bridge double. It sees only the allowed manifest fields."""
    positions = search._validate_request(request)
    success = best is not None
    return dict(id=request["id"], positions=positions, samples=len(request["samples"]),
                config=dict(search._LIMITS, initial_step_size=request["step_size"]),
                status="converged" if success else "failed", reason=None if success else "no fit",
                best_position=best, best_hfr=1.5 if success else None,
                fit=dict(optimal_position=best, r_squared=.96, predicted_hfr=1.5) if success else None)


def measured_minimum(request):
    positions = search._validate_request(request)
    vals = {x: [r["hfr"] for r in request["samples"] if r["position"] == x] for x in positions}
    valid = [x for x in positions if vals[x]]
    if len(valid) >= 5:
        x = min(valid, key=lambda p: median(vals[p]))
        if valid[1] < x < valid[-2]:
            return reply(request, x)
    return reply(request)


@pytest.mark.parametrize("offset", [0, -100, 100, -200, 200, -300, 300, -450, 450])
def test_paired_start_and_single_bounded_recovery(offset):
    start = 10000 + offset
    direct = search.run_search(start, frames, measured_minimum)
    recovered = search.run_search(start, frames, measured_minimum, recover=True)
    assert recovered["coarse"] == direct["coarse"]
    assert recovered["requests"][0] == direct["requests"][0]
    assert direct["recovery"] is None
    assert direct["best_position"] == (10000 if abs(offset) <= 100 else None)
    assert recovered["best_position"] == (10000 if abs(offset) <= 300 else None)
    assert (recovered["recovery"] is not None) == (abs(offset) > 100)
    for result in [direct, recovered]:
        path = result["path"]
        assert path[0] == start
        assert path[-1] == (result["best_position"] or start)
        assert max(abs(a-b) for a, b in zip(path, path[1:])) <= 500
        assert result["travel"] == sum(abs(a-b) for a, b in zip(path, path[1:])) <= 5000
        assert len(result["requests"]) <= 3
    if offset >= 200:
        # The direct high-to-low jump is 550. A transit waypoint is mandatory.
        assert recovered["path"][7:10] == [start + 150, start - 250, start - 400]


def test_fresh_exposures_are_requested_after_the_first_fit_only():
    events = []

    def measure(stage, positions):
        events.append((stage, positions[3]))
        return frames(stage, positions)

    def bridge(req):
        events.append(("fit", req["start_position"]))
        assert all(set(row) == {"hfr", "position", "star_count"} for row in req["samples"])
        return reply(req, 10007 if req["step_size"] == 50 else 10001)

    out = search.run_search(10000, measure, bridge)
    assert events == [("coarse", 10000), ("fit", 10000), ("fine", 10007), ("fit", 10007)]
    assert out["best_position"] == 10001
    assert out["decision"] == "rust_fit"
    assert out["requests"][1]["positions"] == list(range(9932, 10083, 25))


def test_provisional_bracket_never_acts_as_a_fit():
    out = search.run_search(10000, frames, reply)
    assert out["decision"] == "observed_bracket"
    assert out["fine"]["status"] == "failed"
    assert out["reason"] == "fine_fit_failed"
    assert out["best_position"] is None
    assert out["path"][-1] == 10000
    # A fine refusal also discards an earlier valid coarse fit.
    out = search.run_search(10000, frames,
                            lambda req: reply(req, 10000 if req["step_size"] == 50 else None))
    assert out["coarse"]["status"] == "converged"
    assert out["best_position"] is None


def test_failed_coarse_with_repeated_interior_dip_allows_fine():
    result = search.run_search(10100, frames, measured_minimum, recover=True)
    assert result["decision"] == "observed_bracket"
    assert result["recovery"] is None
    assert result["requests"][1]["center"] == 10000
    assert result["best_position"] == 10000


def test_marginal_medians_are_insufficient_without_repeat_agreement():
    # The medians show a trough. Only a single exposure index supports both sides.
    def conflicting(stage, positions):
        values = {9950: [2., 2., .9], 10000: [1., 1., 1.], 10050: [2., .9, 2.]}
        items = frames(stage, positions)
        for i, r in enumerate(items):
            if r["position"] in values:
                r["hfr"] = values[r["position"]][i % 3]
        return items

    result = search.run_search(10000, conflicting, reply, recover=True)
    assert result["reason"] == "no_coarse_bracket"
    assert len(result["requests"]) == 1


def test_no_edge_recovery_when_repeated_trend_is_inconsistent():
    def disagree(stage, positions):
        items = frames(stage, positions, target=10400)
        values = {10050: [4., 4., 1.], 10100: [3., 3., 3.], 10150: [2., 4., 2.]}
        for i, r in enumerate(items):
            if r["position"] in values:
                r["hfr"] = values[r["position"]][i % 3]
        return items

    out = search.run_search(10000, disagree, reply, recover=True)
    assert out["reason"] == "no_coarse_bracket"
    assert out["recovery"] is None


@pytest.mark.parametrize("valid", [0, 4])
def test_missing_exposures_cannot_become_extra_geometric_support(valid):
    def sparse(stage, positions):
        items = frames(stage, positions)
        for item in items[3*valid:]:
            item.update(star_count=0, hfr=None)
        return items

    out = search.run_search(10000, sparse, measured_minimum, recover=True)
    assert out["coarse"]["samples"] == valid * 3
    assert len(out["requests"][0]["frames"]) == 21
    assert out["reason"] == "no_coarse_bracket"


def test_confident_but_contradicted_fine_fit_is_rejected():
    def contrary(stage, positions):
        return frames(stage, positions, target=10000 if stage == "coarse" else 10050)

    out = search.run_search(10000, contrary, lambda req: reply(req, 10000))
    assert out["fine"]["status"] == "converged"
    assert out["reason"] == "unsupported_fine_minimum"
    assert out["best_position"] is None


def test_invalid_grid_and_travel_reservations_stop_before_exposure(monkeypatch):
    def forbidden(*args):
        raise AssertionError("No exposure or bridge call allowed")

    for start in (0, 149, 50000):
        result = search.run_search(start, forbidden, forbidden)
        assert result["reason"] == "unsafe_coarse_grid"
        assert result["travel"] == 0
    for start in (-1, 50001, True, 10000.2):
        with pytest.raises(ValueError):
            search.run_search(start, forbidden, forbidden)
    # 450 reaches the last coarse station, but cannot reserve a safe return.
    monkeypatch.setitem(search._LIMITS, "max_total_travel_per_run", 450)
    assert search.run_search(10000, forbidden, forbidden)["reason"] == "unsafe_coarse_grid"
    monkeypatch.setitem(search._LIMITS, "max_total_travel_per_run", 750)
    out = search.run_search(10000, frames, measured_minimum)
    assert out["reason"] == "unsafe_fine_grid"
    assert out["travel"] == 600
    assert out["path"][-1] == 10000


def test_recovery_limit_is_checked_before_new_capture():
    out = search.run_search(300, lambda stage, positions: frames(stage, positions, target=0),
                            measured_minimum, recover=True)
    assert out["reason"] == "unsafe_recovery_grid"
    assert len(out["requests"]) == 1
    assert out["path"][-1] == 300


@pytest.mark.parametrize("bad", [{"hfr": -1.}, {"hfr": float("nan")}, {"hfr": None},
                                 {"hfr": 0.}, {"star_count": True}, {"position": 10001},
                                 {"frame_id": ""}, {"truth": 10000}])
def test_malformed_exposures_abort(bad):
    def invalid(stage, positions):
        items = frames(stage, positions)
        items[0].update(bad)
        return items

    with pytest.raises(ValueError):
        search.run_search(10000, invalid, measured_minimum)


def test_missing_and_reused_frame_ids_abort():
    with pytest.raises(ValueError, match="exposures"):
        search.run_search(10000, lambda stage, p: frames(stage, p)[:-1], measured_minimum)
    with pytest.raises(ValueError, match="reused"):
        search.run_search(10000, lambda stage, p: frames("coarse", p), measured_minimum)


@pytest.mark.parametrize("change", ["config", "samples", "confidence", "boundary"])
def test_reject_inconsistent_bridge_evidence(change):
    def malformed(req):
        row = reply(req, 10000)
        if change == "config":
            row["config"]["max_position"] = 50001
        elif change == "samples":
            row["samples"] -= 1
        elif change == "confidence":
            row["fit"]["r_squared"] = .599
        else:
            row["fit"]["optimal_position"] = row["best_position"] = 9850
        return row

    with pytest.raises(ValueError):
        search.run_search(10000, frames, malformed)


def test_bridge_manifest_and_response_cannot_be_overwritten(tmp_path, monkeypatch):
    def replay(command, *, env, stdout, stderr, check, timeout):
        assert command[1:] == ["focus_eval_bridge", "--ignored", "--nocapture", "--test-threads=1"]
        with open(env["ACHERNAR_FOCUS_EVAL_MANIFEST"]) as stream:
            request, = json.load(stream)
        with open(env["ACHERNAR_FOCUS_EVAL_OUT"], "x") as stream:
            json.dump([measured_minimum(request)], stream)

    monkeypatch.setattr(search.subprocess, "run", replay)
    bridge = search.RustBridge(__file__, tmp_path)
    out = search.run_search(10000, frames, bridge, run_id="case/one")
    assert out["best_position"] == 10000
    assert len(list(tmp_path.glob("*/response.json"))) == 2
    with pytest.raises(FileExistsError):
        search.run_search(10000, frames, bridge, run_id="case/one")


def _directional_frames(stage, positions, direction, count=3):
    items = frames(stage, positions)
    if stage == "coarse":
        keep = set(positions[-count:] if direction > 0 else positions[:count])
        for row in items:
            if row["position"] not in keep:
                row.update(star_count=0, hfr=None)
    return items


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("count", [3, 4])
def test_sparse_directional_recovery_requires_explicit_opt_in(direction, count):
    def acquire(stage, positions):
        return _directional_frames(stage, positions, direction, count)

    start = 10000 - direction * 250
    original = search.run_search(start, acquire, measured_minimum, recover=True)
    assert original["reason"] == "no_coarse_bracket"
    assert original["recovery"] is None
    assert len(original["requests"]) == 1
    result = search.run_search(start, acquire, measured_minimum, recover=True, sparse_recovery=True)
    assert result["sparse_recovery"]
    assert result["best_position"] == 10000
    assert result["requests"][1]["center"] == 10000
    assert [r["stage"] for r in result["requests"]] == ["coarse", "recovery", "fine"]
    assert result["coarse"]["samples"] == 3 * count
    assert original["coarse"] == result["coarse"]
    with pytest.raises(ValueError, match="recovery arm"):
        search.run_search(start, acquire, measured_minimum, sparse_recovery=True)


@pytest.mark.parametrize("condition", ["starless", "two", "missing_repeat", "gap",
                                       "flat", "noisy", "reverse", "one_repeat"])
def test_sparse_rejects_unsupported_trends(condition):
    def acquire(stage, positions):
        assert stage == "coarse"
        raw = _directional_frames(stage, positions, 1)
        for idx, row in enumerate(raw):
            x = row["position"]
            repeat = idx % 3
            if x not in positions[-3:]:
                continue
            station = positions[-3:].index(x)
            if (condition == "starless" or (condition == "two" and station == 0)
                    or (condition == "missing_repeat" and repeat != station)
                    or (condition == "gap" and station == 1)):
                row.update(star_count=0, hfr=None)
            elif condition == "flat":
                row["hfr"] = 3.
            elif condition == "noisy":
                row["hfr"] = [3., 4., 1.][station]
            elif condition == "reverse":
                row["hfr"] = [1., 2., 3.][station]
            elif condition == "one_repeat":
                # Station medians descend, but only one complete repeat does.
                row["hfr"] = [[4., 4., 1.], [3., 3., 3.], [2., 4., 2.]][station][repeat]
        return raw

    out = search.run_search(9750, acquire, measured_minimum, recover=True, sparse_recovery=True)
    assert out["reason"] == "no_coarse_bracket"
    assert out["best_position"] is None
    assert out["recovery"] is None
    assert out["path"][-1] == 9750


@pytest.mark.parametrize("missing_stage", ["recovery", "fine"])
def test_spurious_first_trend_cannot_supply_support_for_later_stages(missing_stage):
    def acquire(stage, positions):
        items = _directional_frames(stage, positions, 1)
        if stage == missing_stage:
            for row in items:
                row.update(hfr=None, star_count=0)
        return items

    result = search.run_search(9750, acquire, measured_minimum, recover=True, sparse_recovery=True)
    assert result["status"] == "failed"
    assert result["best_position"] is None
    assert result["reason"] == ("fine_fit_failed" if missing_stage == "fine" else "no_recovery_bracket")
    assert result["path"][-1] == 9750
    assert sum(r["stage"] == "recovery" for r in result["requests"]) == 1


@pytest.mark.parametrize("challenger,nearest,veto", [
    ([1.4, 1.5, 1.6], [1.7, 1.8, 1.9], True),
    ([1.4, 1.5, 1.7], [1.7, 1.8, 1.9], False),  # touching
    ([1.4, 1.5, 1.8], [1.7, 1.8, 1.9], False),  # overlapping
    ([1.4, None, 1.6], [1.7, 1.8, 1.9], False),
    ([1.4, 1.5, 1.6], [1.7, None, 1.9], False),
])
def test_fine_veto_requires_strictly_separated_complete_repeats(challenger, nearest, veto):
    columns = {9900: challenger, 9975: [None, None, None], 10000: nearest}
    assert search._contradicted_fine_minimum(columns, 9997.3) is veto


def test_exact_midpoint_requires_dominating_both_nearest_stations():
    columns = {9975: [1.2, 1.3], 10000: [1.25, 1.4], 10025: [1.5, 1.6]}
    assert not search._contradicted_fine_minimum(columns, 10012.5)
    assert search._contradicted_fine_minimum(columns, 10012.50001)
    columns[10000] = [1.4, 1.5]
    assert search._contradicted_fine_minimum(columns, 10012.5)
    columns[10000] = [1.4, None]
    assert not search._contradicted_fine_minimum(columns, 10012.5)


def test_fine_veto_returns_to_start_without_changing_acquisition_or_rust_fit():
    def acquire(stage, positions):
        return frames(stage, positions, target=10025 if stage == "fine" else 10000)

    result = search.run_search(10000, acquire, lambda req: reply(req, 10000))
    assert result["reason"] == "contradicted_fine_minimum"
    assert result["status"] == "failed" and result["best_position"] is None
    assert result["fine"]["status"] == "converged"
    assert result["fine"]["best_position"] == result["coarse"]["best_position"] == 10000
    assert [r["stage"] for r in result["requests"]] == ["coarse", "fine"]
    assert result["path"][-1] == 10000


def test_fine_veto_keeps_unrounded_midpoint_when_only_one_nearest_is_beaten():
    def fit(req):
        if req["step_size"] == 50:
            return reply(req, 10000)
        row = reply(req, 10013)
        row["fit"]["optimal_position"] = 10012.5
        return row

    out = search.run_search(10000, frames, fit)
    assert out["status"] == "converged"
    assert out["best_position"] == 10013
