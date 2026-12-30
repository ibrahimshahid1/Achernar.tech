"""Content-free controls for the paired design and its replay."""

import sqlite3
from collections import Counter
from datetime import date, timedelta
from fractions import Fraction
from itertools import pairwise
from math import comb

import numpy as np
import pytest

from ml.eval import coc_night_design as design
from ml.eval import coc_night_replay as replay


def test_buffer_and_eligibility_before_sampling(tmp_path):
    path = tmp_path / "pairs.db"
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE pairs(sample_id,training_eligible,exclusion);
        CREATE TABLE geometry(sample_id,mask_id);
        INSERT INTO pairs VALUES('2019-12-31-21-00-00',1,NULL),
          ('2020-01-03-21-00-00',0,NULL),('2020-01-04-21-00-00',1,'blocked'),
          ('2020-01-05-21-00-00',1,NULL);
        INSERT INTO geometry VALUES('2020-01-05-21-00-00','m');
    """)
    db.close()
    blocked = design.margins(["2020-01-01-00-00-00"])
    assert blocked == {date(2019, 12, 31), date(2020, 1, 1), date(2020, 1, 2)}
    assert list(design.frame_index(path, blocked)) == [date(2020, 1, 5)]
    with pytest.raises(ValueError, match="snapshot"):
        design.inventory(path, tmp_path)


def test_midnight_ambiguous_clock_and_geometry_change():
    a = date(2023, 9, 25)
    b = a + design.DAY
    groups = {
        a: [("2023-09-25-21-00-00", "a"), ("2023-09-25-23-01-00", "a"), ("2023-09-25-23-01-00_1", "a")],
        b: [("2023-09-26-01-02-00", "b"), ("2023-09-26-05-00-00", "b")],
        design.CHANGE: [],
        design.CHANGE + design.DAY: [],
    }
    windows = design.window_catalog(groups)
    assert windows == {a: [groups[a][0], None, groups[b][0], None]}
    del groups[b]
    assert not design.window_catalog(groups)


def test_balanced_rehearsal_never_fills_a_gap_by_moving_slots():
    windows = {
        date(year, month, day): [("x", "m"), None, None, None]
        for year in (2020, 2024)
        for month in range(1, 13)
        for day in range(1, 15)
    }
    result = design.pilot(windows)
    assert result == design.pilot(dict(reversed(list(windows.items()))))
    assert len(result) == 64 and set(Counter(b["cell"] for b in result).values()) == {8}
    assert any(b["slots"][b["anchor_index"]] is None for b in result)
    days = [date.fromisoformat(b["start"]) for b in result]
    assert all(b - a >= timedelta(days=3) for a, b in pairwise(days))
    with pytest.raises(ValueError):
        design.pilot({k: v for k, v in windows.items() if k.year < 2024})


def test_exact_conditioning_including_zero_discordance():
    cut = design.critical_counts(160)
    assert cut[0] == 1 and cut[6] == 7 and cut[7] == 7

    def tail(n, w):
        return 80 * sum(comb(n, j) for j in range(w, n + 1))

    for n in range(161):
        assert tail(n, cut[n]) <= 2**n < tail(n, cut[n] - 1)
    assert design.exact_pass(np.array([0, 6, 7]), np.zeros(3, dtype=int)).tolist() == [False, False, True]


def test_joint_power_preserves_pairs_and_effect_size():
    a, b, c, d, e, f, u, tie = design.probabilities(0.03, 0.01, 0.0025)
    assert a - b + c - d == pytest.approx(0.01)
    assert a - b + e - f == pytest.approx(0.01)
    assert a + b + c + d + e + f + u + tie == pytest.approx(1)
    with pytest.raises(ValueError):
        design.probabilities(0.01, 0.02, 0)

    def trial(u):
        return design.scenario(0.03, 0.02, u, sizes=(128, 1024), trials=4000)

    good = trial(0)
    assert good == trial(0)
    assert good["points"][-1]["joint"] > trial(0.005)["points"][-1]["joint"]
    for p in good["points"]:
        assert p["joint"] <= min(p["good"], p["bad"])


def test_continuous_assumptions_change_required_nights():
    assert design.paired_mae_size(5, 1, 1, 0) == design.paired_mae_size(5, 1, 4, 1) == 197
    assert design.paired_mae_size(5, 1, 4, 0.5) == 123
    with pytest.raises(ValueError):
        design.paired_mae_size(5, 1, 0, 0.5)


def test_uncertainty_on_dispersion_preserves_whole_groups():
    g = ["a", "a", "b", "c"]
    lo, hi = replay.group_sd_bounds(g, [(1, 2), (3, 4), (4, 6), (7, 9)])
    assert (lo, hi) == pytest.approx([np.sqrt(3), np.sqrt(15)])
    for a in (2, 2.5, 3):
        for b in (4, 5, 6):
            for c in (7, 8, 9):
                assert lo <= np.std([a, b, c], ddof=1) <= hi
    fixed = replay.group_sd_bounds(g, [(1, 1), (3, 3), (6, 6), (7, 7)])
    assert fixed == pytest.approx([np.std([2, 6, 7], ddof=1)] * 2)
    with pytest.raises(ValueError):
        replay.group_sd_bounds(["a", "b"], [(2, 1), (3, 5)])


def test_paired_resampling_uses_groups_and_keeps_zeroes():
    g = ["a", "a", "a", "b"]
    v = [[0, 0]] * 3 + [[1, -2]]
    r = replay.paired_bootstrap(g, v, draws=250)
    assert r["equal_group"]["estimate"] == [0.5, -1]
    assert r["omit_one_group"] == {"a": [1, -2], "b": [0, 0]}
    assert r["equal_exposure"]["estimate"] == [0.25, -0.5]
    assert r["equal_group"]["endpoint_percentiles"] == [[0, 1], [-2, 0]]
    assert replay.paired_bootstrap(g * 2, v * 2, draws=250)["equal_group"] == r["equal_group"]
    with pytest.raises(ValueError):
        replay.paired_bootstrap(["a"] * 4, v)


@pytest.mark.parametrize("counts", [[1, 1, 3], [0, 0, 0], [2, 0, 4], [0, 4, 2]])
def test_joint_mae_limits_match_all_small_completions(counts):
    a, b = Fraction(1, 5), Fraction(3, 4)
    clear, cloud, blocked = counts
    errors = [
        100 * float(abs(a - Fraction(c, n)) - abs(b - Fraction(c, n)))
        for n in range(max(clear + cloud, 1), 9 - blocked)
        for c in range(cloud, n - clear + 1)
    ]
    assert replay.error_change(counts, 8, a, b) == pytest.approx([min(errors), max(errors)])
    assert replay.error_change([0, 0, 8], 8, a, b) is None


def test_veto_and_estimator_changes_are_distinct():
    row = {"counts": [7, 0, 3], "support": 10}
    a, b = Fraction(1, 4), Fraction(3, 4)
    assert replay.bad_change(row, a, b) == [-1, -1]
    assert replay.bad_change(row, None, b) == [-1, -1]
    assert replay.bad_change(row, a, None) == [0, 0]
    assert replay.bad_change(row, None, None) == [0, 0]
    row["counts"] = [0, 0, 0]
    assert replay.bad_change(row, a, a) == [0, 0]
    assert replay.bad_change(row, a, b) == [-1, 1]


def test_join_keeps_one_median_and_checks_released_value():
    r = {
        "name": "x",
        "episode": "g",
        "fold": 2,
        "original_history": "paired",
        "support": 160,
        "modes": {
            "registered": {"predictions": {}},
            "cold_existing": {"predictions": {"q3_span100": {"ratio": [1, 5]}}},
        },
    }
    calls = [
        {
            "name": "x",
            "group": "g",
            "seed": seed,
            "fold": 2,
            "history": "paired",
            "camera": {"support": 10, "blocked": 0, "visible": 10, "current_cloud": i, "cloud": 10 - i},
        }
        for i, seed in enumerate((17, 18, 19), 1)
    ]
    assert list(replay.join([r], calls)) == [(r, Fraction(1, 5), Fraction(4, 5), True, False)]
    with pytest.raises(ValueError, match="Duplicate seed"):
        list(replay.join([r], calls + calls[:1]))
    with pytest.raises(ValueError, match="Missing seed"):
        list(replay.join([r], calls[:2]))
    r["modes"]["cold_existing"]["predictions"]["q3_span100"]["ratio"] = [1, 2]
    with pytest.raises(ValueError, match="Changed reporting"):
        list(replay.join([r], calls))
