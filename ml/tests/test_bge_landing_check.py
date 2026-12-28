import numpy as np
import pytest

from ml.eval.bge import landing_check as study
from ml.eval.bge import trajectory_focus as sim


def scan_row():
    seed = study.SEEDS[0]
    history = sim.Timeline(10000, sim.Timing(), 20, sim.directions(seed)[0])
    captures, widths = {}, []
    positions = study.progressive.classic.grid(history.start, study.progressive.STATIONS, study.progressive.STEP)
    for position in positions:
        history.move(position)
        for repeat in range(sim.EXPOSURES):
            ident = f"frame{len(widths)}"
            captures[ident] = history.exposure("coarse", repeat)
            widths.append(dict(position=position, frame_id=ident))
    return dict(
        condition="all", seed=seed, field="compact_gaussian", offset=0,
        wide=dict(captures=captures, raw_widths=widths),
    )


def test_gap_replays_only_causally_changed_wide_scan_images():
    row = scan_row()
    for gap, n in ((20, 0), (40, 3), (60, 6)):
        samples = list(study.wide_samples(row, gap))
        assert [sample.index for sample in samples if not sample.unchanged] == list(range(n))
        assert all(s.capture["exposure_mid_ms"] == s.saved["exposure_mid_ms"] for s in samples)
    row["wide"]["captures"]["frame27"]["exposure_mid_ms"] += 1
    with pytest.raises(ValueError, match="timeline"):
        list(study.wide_samples(row, 40))


def test_gate_uses_only_anchored_stellar_widths_and_refuses_insufficient_support(monkeypatch):
    stars = [((1, 2), 1.0), ((3, 4), 1.0), ((5, 6), 1.0)]
    image = np.ones((20, 20))
    for widths, status, matched in (
        ((1.2, 1.2, None), "reject", 2),
        ((1.05, 1.05, None), "accept", 2),
        ((1.0, None, None), "unobservable", 1),
    ):
        values = iter(widths)
        monkeypatch.setattr(study, "batch_width", lambda *_: next(values))
        result = study.hfr_gate(stars, image, {})
        assert (result["status"], result["matched"]) == (status, matched)


def test_unobservable_landing_still_charges_the_feedback_exposure(monkeypatch):
    row = scan_row()
    case = study.terminal_study.key(row)
    history = sim.Timeline(10000, sim.Timing(), 20, 1)
    history.move(10200)
    history.exposure("coarse", 0)
    history.frames.append("sample")
    monkeypatch.setattr(study, "anchor_stars", lambda *_: (10000, []))
    arms, gate = study.treatments(case, history, 10000, [])
    assert gate["status"] == "unobservable"
    assert arms["screen"]["target"] is None
    assert arms["reseat"] == arms["screen"]
    assert arms["screen"]["exposures"] == arms["preload25"]["exposures"] + 1
    assert arms["screen"]["elapsed_ms"] >= arms["preload25"]["elapsed_ms"] + 1500


def test_feedback_reseat_has_one_exposure_and_keeps_its_unconfirmed_status(monkeypatch):
    row = scan_row()
    case = study.terminal_study.key(row)
    history = sim.Timeline(10000, sim.Timing(), 60, 1)
    history.move(10200)
    history.exposure("coarse", 0)
    history.frames.append("sample")
    monkeypatch.setattr(study, "anchor_stars", lambda *_: (10000, []))
    monkeypatch.setattr(study, "hfr_gate", lambda *_: dict(status="reject", matched=4))
    arms, gate = study.treatments(case, history, 10000, [])
    assert gate["status"] == "reject"
    assert arms["preload25"]["applied"] == 10035
    assert arms["screen"]["target"] is None
    assert arms["reseat"]["applied"] == 10000
    assert arms["reseat"]["action"] == "reseat_unconfirmed"
    assert arms["reseat"]["exposures"] == 2
    assert arms["reseat"]["elapsed_ms"] > arms["preload25"]["elapsed_ms"] + 1500


def test_feedback_preflights_a_return_before_making_a_budget_tight_landing(monkeypatch):
    case = study.terminal_study.key(scan_row())
    history = sim.Timeline(10000, sim.Timing(), 60, 1)
    for target in (10050, 10000, 10500, 10000, 10500):
        history.move(target)
    history.exposure("coarse", 0)
    history.frames.append("sample")

    def late_reference(*_):
        pytest.fail("Reference should be unused when the return cannot fit")

    monkeypatch.setattr(study, "anchor_stars", late_reference)
    arms, gate = study.treatments(case, history, 10150, [])
    assert gate["status"] == "return_budget"
    assert arms["preload25"]["target"] == 10150
    assert arms["screen"]["target"] is None
    assert arms["screen"]["applied"] != 10000
    assert arms["screen"]["travel"] == sim.TRAVEL_CAP
    assert arms["screen"]["exposures"] == 1
