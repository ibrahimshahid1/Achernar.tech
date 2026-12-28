"""Safety checks for the independent positional witness in IBR-80."""

import pytest

from ml.eval.bge import glow_witness, glow_witness_study


FIRST = {key: (10. * i, 30. * i) for i, key in enumerate(glow_witness.REFERENCE_IDS)}
SECOND = {key: (x - 44., y + 2.) for key, (x, y) in FIRST.items()}
PRIOR = (-43.5, 2.5)
PUPIL = (-44.1, 2.1)


def check(second=SECOND, prior=PRIOR, pupil=PUPIL, refined=True):
    return glow_witness.corroborate(FIRST, second, external_xy=prior, pupil_xy=pupil, pupil_refined=refined)


def test_exact_displacements_provide_a_bounded_rectangle():
    result = check()
    assert result.accepted
    assert result.lower_xy == pytest.approx((-44.4, 1.6))
    assert result.upper_xy == pytest.approx((-43.6, 2.4))


def test_missing_ids_and_corrupted_positions_fail_closed():
    assert check(None).reason == "missing_witness"
    assert check({key: SECOND[key] for key in ("A", "B", "C", "D")}).reason == "reference_inventory"
    assert check(dict(SECOND, E=SECOND["D"])).reason == "invalid_reference_position"
    assert check(dict(SECOND, E=(float("nan"), 500.))).reason == "invalid_reference_position"
    assert check(dict(SECOND, E=(True, 500.))).reason == "invalid_reference_position"
    assert check(dict(SECOND, E="wrong")).reason == "invalid_reference_position"


def test_all_reference_residuals_are_required():
    x, y = SECOND["E"]
    assert check(dict(SECOND, E=(x, y + 1.5))).reason == "inconsistent_reference_residuals"


def test_enforce_external_radial_pointing_bound():
    shifted = {key: (x + 5., y) for key, (x, y) in SECOND.items()}
    assert check(shifted).reason == "witness_outside_pointing_bound"
    assert check(pupil=(-44., 5.1)).reason == "pupil_outside_pointing_bound"
    # The witness center falls inside this prior, but the rectangle crosses the edge.
    assert check(prior=(-41.7, 2.)).reason == "witness_outside_pointing_bound"


def test_a_prior_guess_cannot_stand_in_for_measured_pupil_translation():
    assert check(refined=False).reason == "pupil_motion_unmeasured"
    assert check(pupil=(float("inf"), 2.)).reason == "invalid_motion"


def test_distinguish_motion_disagreement_and_subpixel_alias():
    assert check(pupil=(-45.05, 2.05)).reason == "pupil_disagreement"
    assert check(pupil=(-44.25, 2.)).accepted


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("missing_epoch", "missing_witness"),
        ("missing_id", "reference_inventory"),
        ("nonfinite", "invalid_reference_position"),
        ("inconsistent", "inconsistent_reference_residuals"),
        ("out_of_bound", "witness_outside_pointing_bound"),
    ],
)
def test_simulated_corrupt_guide_references_are_rejected(fault, reason):
    seed, side = 1828014701, "left"
    first, second, prior = glow_witness_study.simulate_guides(seed, side, fault)
    actual, _ = glow_witness_study._archived_pointing(seed, side)
    result = glow_witness.corroborate(first, second, external_xy=prior, pupil_xy=tuple(actual), pupil_refined=True)
    assert result.reason == reason


def test_archive_reader_requires_the_original_rows(tmp_path):
    for name in glow_witness_study.ARCHIVE_DIGESTS:
        (tmp_path / name).write_text("{}")
    with pytest.raises(ValueError, match="pinned bytes"):
        glow_witness_study.archived_rows(tmp_path)
