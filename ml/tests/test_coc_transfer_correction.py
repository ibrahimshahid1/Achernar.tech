"""Invariants of the research correction and its partial-label comparisons."""
import numpy as np
import pytest

from ml.eval.coc_transfer_summary import absolute_error_bounds, paired_error_bounds
from ml.train import coc_transfer_correction as correction


def test_receipt_binds_training_and_evaluation_with_identical_basenames():
    from ml.eval import coc_transfer_correction as replay
    from ml.data_pipeline.public_common import sha256_file

    sources = replay.sources()
    assert sources["train/coc_transfer_correction.py"] == sha256_file(correction.__file__)
    assert sources["eval/coc_transfer_correction.py"] == sha256_file(replay.__file__)


def test_only_scores_are_used_and_obstruction_and_ties_are_preserved():
    head = correction.Correction(((-2, 0), (0, 1), (2, 4)), (1/6, 0, 0))
    scores = np.array([[1, 1, 1], [1, 0.875, 1], [1, 1, 1.125], [0, 0, -16]], dtype=float)
    baseline, candidate, shift = head.predict(scores)
    np.testing.assert_array_equal(baseline, [0, 0, 2, 0])
    np.testing.assert_array_equal(candidate, [1, 1, 2, 0])
    assert shift[2] == shift[3] == 0
    assert np.max(abs(shift)) <= correction.MAX_SHIFT
    variations = ((scores + np.arange(len(scores))[:, None], slice(None)),
                  (scores[::-1], slice(None, None, -1)))
    for changed, matching in variations:
        original, adjusted, delta = head.predict(changed)
        np.testing.assert_equal((original, adjusted, delta),
                                (baseline[matching], candidate[matching], shift[matching]))

    # There is no input that can pass direct appearance, a prior, or clock metadata.
    for key in ("rgb", "brightness", "texture", "prior", "age", "timestamp", "camera"):
        with pytest.raises(TypeError):
            head.predict(scores, **{key: np.zeros_like(scores)})
    with pytest.raises(ValueError):
        head.predict(np.pad(scores, ((0, 0), (0, 6))))


def test_fit_only_reads_sampled_labeled_sky_with_rgb_visibility():
    scores = np.array([[1, 0, -1], [1, 2, -1], [1, 0, -1], [1, 0, -1], [1, 0, 3], [1, 0, -1]])
    truth = np.array([0, 1, 2, 255, 0, 0])
    x, y = correction.training_pixels(scores, truth, np.array([1, 1, 1, 1, 1, 0], bool))
    np.testing.assert_array_equal(y, [0, 1])
    np.testing.assert_array_equal(x, [[-1, 2], [1, 3]])


def test_fit_is_bounded_and_duplicate_pixels_do_not_reweight_an_image():
    x = np.array([[-0.4, 2], [0.2, 3], [0.1, 1], [0.4, 4]])
    y = np.array([1, 1, 0, 1])
    z = x + np.array([0.125, 0.25])
    head, receipt = correction.fit([("a", x, y), ("b", z, 1-y)])
    second, _ = correction.fit([("a", np.repeat(x, 2, axis=0), np.repeat(y, 2)), ("b", z, 1-y)])
    np.testing.assert_allclose(head.coefficients, second.coefficients, atol=1e-12, rtol=0)
    assert receipt["objective"] <= receipt["initial_objective"]
    assert abs(np.asarray(head.coefficients)).sum() <= correction.MAX_SHIFT


def test_paired_mae_bounds_use_one_common_unknown_truth():
    assert absolute_error_bounds((0.25, 0.5), 0.125) == (0.125, 0.375)
    assert paired_error_bounds((0.25, 0.5), 0.125, 0.25) == (-0.125, -0.125)
    assert paired_error_bounds((0.25, 0.75), 0.375, 0.5) == (-0.125, 0.125)
