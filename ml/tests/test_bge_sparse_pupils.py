"""Tests for native sparse-donor exclusion, accounting, and image scoring."""

import numpy as np
import pytest

from ml.eval.bge import companions
from ml.eval.bge import empirical_pupils as empirical
from ml.eval.bge import sparse_pupils as sparse
from ml.eval.bge import sparse_study as study


def _donor(x, y, radius):
    image = sparse._analytic(radius)
    return empirical.Donor(x, y, radius, image / (image.sum() * empirical.GRID_STEP**2))


def _station(donors):
    image = np.zeros((100, 100), dtype=np.float32)
    exp = companions.Exposure(image, np.zeros(image.shape, dtype=bool), [], [])
    return empirical.Station(exp, [], tuple(donors), 10.0)


def test_native_tracking_counts_physical_peers_and_excludes_the_whole_target():
    before = _station([_donor(30, 30, 25), _donor(118, 40, 25), _donor(240, 39, 25)])
    after = _station([_donor(31, 30, 29), _donor(119, 40, 29), _donor(241, 39, 29)])
    anchors = (dict(x=30, y=30, r=25), dict(x=31, y=30, r=29))
    tracks = sparse._tracks((before, after), anchors)
    assert len(tracks) == 1
    assert [p.x for p in tracks[0]] == [240, 241]


def test_single_track_uses_the_independent_analytic_confirmation():
    anchor = (dict(r=25), dict(r=29))
    track = (_donor(240, 39, 25), _donor(241, 39, 29))
    folds, disagreement = sparse._folds([track], anchor)
    for station, (proposal, validation) in enumerate(folds):
        assert len(proposal.donor_centers) == 1
        assert len(validation.donor_centers) == 0
        assert validation.image.sum() * empirical.GRID_STEP**2 == pytest.approx(1.0)
        assert validation.hfr_scale == pytest.approx(0.74, abs=0.03)
    assert disagreement < 0.01


def test_filtered_science_image_energy_penalizes_false_subtraction():
    y, x = np.indices((96, 96))
    template = sparse._template([], 0, 24.0, np.zeros(2))
    q = empirical.Candidate(49.0, 51.0, 24.0, 26000.0, 18.0, 12.0, (8.0, 7.0))
    measurement = sparse.Measurement(q, template)
    true_light = q.flux_adu * template.evaluate(x, y, (q.x, q.y), q.radius)
    matched = study._science_image([(true_light, x, y, [])], [(measurement, measurement)])[0]
    absent = study._science_image([(np.zeros_like(true_light), x, y, [])], [(measurement, measurement)])[0]
    assert matched["after"] < 1e-5 * matched["before"]
    assert absent["before"] == 0
    assert absent["after"] > 0


def test_no_peers_declines_before_any_image_fit():
    decision = sparse.search((), (), [], 5)
    assert decision.reason == "no_donors"
    assert decision.measurements is None
