import numpy as np
import pytest

from ml.eval import coc_transfer_tradeoffs as trade


def test_roc_moves_a_whole_tie_together():
    values = np.array([.2, .3, .3, .9])
    cloudy = np.array([False, False, True, True])
    fp, fn = trade.errors(values, cloudy)
    assert fp.tolist() == [0, 0, 1, 2]
    assert fn.tolist() == [2, 1, 0, 0]
    result = trade.match(values, cloudy, 0, 0)
    assert list(result.values()) == [1, 1]
    with pytest.raises(ValueError):
        trade.errors(values, ~np.zeros(4, dtype=bool))


def test_date_deltas_use_strict_majority_and_keep_opposing_errors_separate():
    old = np.array([.8, .7, .3, .8])
    new = np.array([.5, .5, .3, .8])
    y = np.array([False, True, False, True])
    result = trade.fixed_change(new, old, y, ["a", "a", "b", "b"], draws=100)
    assert result["dates_tied"] == 2 and result["valid_draws"] == 100
    delta = result["changes_pp"]
    assert delta["false_cloud_rate"]["value"] == -50
    assert delta["miss_rate"]["value"] == 50
    assert delta["total_error_rate"]["paired_95"] == [0., 0.]
