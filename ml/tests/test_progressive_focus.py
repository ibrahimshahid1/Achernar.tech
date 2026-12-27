"""The decision must not peek at registered or future exposures."""

import math

import pytest

from ml.eval.bge import progressive_focus as fast


def stream(optimum=9900.0, *, sigma=1.0):
    for p in fast.classic.grid(10000, 17, 50):
        for _ in range(3):
            yield dict(position=p, hfr=math.hypot(sigma, (p - optimum) / 52), star_count=6)


def test_short_prefix_is_causal_and_beats_full_cost():
    a = fast.decide(10000, stream())
    assert a["position"] == 9900 and 21 <= a["frames"] < 51

    def cut():
        source = stream()
        for _ in range(a["frames"]):
            yield next(source)
        raise RuntimeError("Future measurement accessed")

    assert fast.decide(10000, cut()) == a


def test_no_early_stop_on_missing_every_other_station_or_weak_flanks():
    cases = list(stream())
    for j, r in enumerate(cases):
        if (j // 3) % 2:
            r.update(star_count=0, hfr=None)
    assert fast.decide(10000, cases) is None
    assert fast.decide(10000, stream(10450)) is None
    assert fast.decide(10000, stream(sigma=1000.0)) is None
    assert fast.decide(10000, [dict(r, hfr=None, star_count=0) for r in cases]) is None


def test_disturbing_nearest_measurement_blocks_a_candidate():
    rows = list(stream())[:33]
    for i in (5, 7):
        for r in rows[3 * i : 3 * i + 2]:
            r.update(star_count=0, hfr=None)
    assert fast.candidate(rows) is None
    rows = list(stream())[:33]
    for r in rows[-3:]:
        r.update(hfr=None, star_count=0)
    assert fast.candidate(rows) is None


def test_invalid_starts_or_interrupted_scan_require_a_failure():
    with pytest.raises(ValueError, match="start"):
        fast.decide(51, stream())
    with pytest.raises(ValueError, match="repeat"):
        fast.decide(10000, list(stream())[:8])
    with pytest.raises(ValueError, match="order"):
        fast.decide(10000, reversed(list(stream())))
