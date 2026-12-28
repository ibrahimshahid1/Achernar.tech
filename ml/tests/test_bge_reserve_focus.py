from itertools import islice
from math import hypot

from ml.eval.bge import reserve_focus as study
from ml.eval.bge import scan_preload, trajectory_focus as sim


def candidate(optimum=9976.0, flanks=2, confidence=.97):
    return dict(
        optimum=optimum, best_position=round(optimum), flanks=flanks,
        positions=7, r_squared=confidence,
    )


def test_known_next_move_can_price_out_the_current_interior_target():
    history, exposures = scan_preload.capture_stream(sim.SEEDS[0], 10300, 60, scan_preload.MARGIN)
    list(islice(exposures, 45))
    assert not study.at_budget_edge(history.path, 9976, history.initial_load, 10650)
    list(islice(exposures, 3))
    assert study.at_budget_edge(history.path, 9976, history.initial_load, 10700)
    list(islice(exposures, 3))
    assert not study.feasible(history.path, 9976, history.initial_load)


def test_same_prefix_consensus_requires_two_flanks_and_agreement():
    assert study.consensus(candidate(9976), candidate(9982)) == 9979
    assert study.consensus(candidate(flanks=1), candidate()) is None
    assert study.consensus(candidate(9970), candidate(9990)) is None
    assert study.persistent_registered(None, candidate(9970), candidate(9979)) == 9979
    assert study.persistent_registered(None, candidate(9970), candidate(9979, confidence=.94)) is None
    assert study.persistent_registered(candidate(9955), candidate(9970), candidate(9979)) is None


def test_relative_fallback_fit_can_use_a_two_flank_measured_prefix():
    frames = [dict(position=x, hfr=hypot(2, (x - 74) / 40), star_count=3) for x in range(0, 301, 50)]
    fit = study.relative_candidate(frames)
    assert fit is not None and fit["best_position"] == 74
    assert fit["flanks"] == 2
    assert study.relative_candidate(frames[1:]) is None


def test_committed_prefix_never_changes_after_later_frames(monkeypatch):
    history, exposures = scan_preload.capture_stream(sim.SEEDS[0], 10000, 60, scan_preload.MARGIN)
    monkeypatch.setattr(study.tracked_prefix, "register", lambda acquired: [m for m, _, _ in acquired])
    monkeypatch.setattr(study, "relative_candidate", lambda rows: None)

    def measured(rows):
        station = len(rows) // sim.EXPOSURES
        return candidate(9976 if station == 7 else 9980, flanks=3) if station >= 7 else None

    monkeypatch.setattr(study.progressive, "candidate", measured)

    def stream():
        for i, exposure in enumerate(exposures):
            if i == 24:
                raise AssertionError("No decision needs a later observation")
            history.frames.append(str(i))
            yield dict(position=exposure["commanded"]), None, {}

    choices = study.decide(history, stream())
    early, prior = choices["first_consensus"]
    later, final = choices["original"]
    assert (early.target, early.station, len(prior.frames)) == (9976, 7, 21)
    assert (later.target, later.station, len(final.frames)) == (9980, 8, 24)
    assert (earlier := choices["edge_consensus"][0]) == later
    assert earlier.source == "single"
