import numpy as np
import pytest

from ml.eval import coc_review_spatial as audit


@pytest.mark.parametrize("axis", audit.PARTITIONS)
def test_every_pixel_is_hidden_once_and_the_buffer_is_not_visible(axis):
    shape = (19, 23)
    visits = np.zeros(shape, dtype=int)
    for hold, fit in audit.blocks(shape, axis, 3):
        visits += hold
        y, x = np.nonzero(hold)
        a, b = np.nonzero(fit)
        assert len(a) and len(x)
        assert np.maximum(abs(a[:, None]-y), abs(b[:, None]-x)).min() == 4
    assert np.all(visits == 1)


def test_hidden_labels_cannot_veto_or_support_their_own_prediction():
    a = np.ones((8, 8), dtype=np.uint8)
    truth = a.copy()
    hold, fit = next(audit.blocks(a.shape, "vertical", 1))
    suggested = audit.test_region(truth, a, a, fit)
    truth[hold] = 2
    assert np.array_equal(audit.test_region(truth, a, a, fit), suggested)
    assert np.all(suggested[hold] == 1)
    assert np.all(audit.test_region(truth, a, a, ~hold | hold) == 255)
    # In this configuration halves along x hide the entire mistake. Each
    # other partition leaves at least one incorrect reference on the fit side.
    result = audit.compare(truth, a, a, gap=1)
    assert result["vertical"][2, 1] == 32
    assert result["vertical"][1, 3] == 32
    assert result["horizontal"][:, 3].sum() == result["quadrants"][:, 3].sum() == 64


def test_unseen_class_and_conflicting_reader_are_both_withheld():
    a = np.array([[0, 1, 0, 0], [1, 2, 2, 0]], dtype=np.uint8)
    b = a.copy()
    b[0, 2] = 1
    fit = np.zeros_like(a, dtype=bool)
    fit[0, :2] = True
    assert audit.test_region(a, a, b, fit).tolist() == [[0, 1, 255, 0], [1, 255, 255, 0]]
    assert np.all(audit.test_region(a, a, b, ~fit & (a == 0)) == 255)
    assert np.all(audit.test_region(a, a, b, fit & ~fit) == 255)


def test_image_and_episode_results_exclude_unseen_pixels_from_precision():
    a = np.array([[0, 0], [2, 255]], dtype=np.uint8)
    b = np.array([[0, 0], [1, 255]], dtype=np.uint8)
    x = audit.compare(a, a, a)["agreement_only"]
    y = audit.compare(a, b, b)["agreement_only"]
    empty = audit.compare(a, a, a)["vertical"]
    m = audit.summarize([("1", "a", x), ("2", "b", y), ("3", "b", y), ("4", "c", empty)])
    assert m["available"] == 12 and m["scored"] == 9
    assert m["images"] == 3 and m["images_with_errors"] == ["2", "3"]
    assert m["episodes"] == 2 and m["episodes_with_errors"] == 1
    assert m["error_pixels"] == 2
    assert m["episode_accuracy"] == pytest.approx(5 / 6)
    assert m["accuracy"] == pytest.approx(7 / 9)
    assert audit.summarize([("5", "a", empty)])["episode_accuracy"] is None


def test_bad_masks_rejected():
    x = np.full((3, 3), 4, dtype=np.uint8)
    with pytest.raises(ValueError, match="spatial control"):
        audit.compare(x, x, x)
