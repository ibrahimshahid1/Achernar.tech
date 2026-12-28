from ml.eval.bge import scan_preload as study
from ml.eval.bge import trajectory_focus as sim


def test_first_exposure_is_already_on_the_increasing_flank():
    seed = sim.SEEDS[1]
    signatures = []
    for gap in study.landing_check.GAPS:
        history, exposures = study.capture_stream(seed, 10000, gap, study.MARGIN)
        captured = *exposures,
        assert history.path[:3] == [10000, 9535, 9600]
        assert all(e["applied"] == e["commanded"] and e["direction"] == 1 for e in captured)
        signatures.append([study.signature(e) for e in captured])
    assert all(s == signatures[0] for s in signatures)
    assert len(signatures[0]) == 51


def test_time_matched_control_preserves_seeing_time_without_taking_up_play():
    row = dict(seed=sim.SEEDS[0], offset=0)
    assert study.first_delay(row["seed"], 10000, 60) == 530
    for gap, differing in ((20, 3), (40, 3), (60, 6)):
        loaded = study.snapshots(row, gap, True)
        direct = study.snapshots(row, gap, False)
        assert [e["exposure_mid_ms"] for e in loaded] == [e["exposure_mid_ms"] for e in direct]
        assert [i for i, (a, b) in enumerate(zip(loaded, direct)) if a["applied"] != b["applied"]] == list(range(differing))


def test_oversized_preload_preflights_hard_limits_and_the_return_reserve():
    assert study.first_route(420, study.MARGIN) is None
    assert study.first_route(10000, 250) == [10000, 9500, 9350, 9600]
    assert study.first_route(10000, 300) is None
    row = dict(condition="all", seed=sim.SEEDS[0], field="compact_gaussian", offset=0)
    cost = study.reserve_only(row, 60, 51, 10000, 250)
    assert cost["refusal"] == "terminal_reserve"
    assert cost["travel"] == sim.TRAVEL_CAP
    assert cost["exposures"] == 51
