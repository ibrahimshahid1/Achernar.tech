import numpy as np

from ml.eval.bge import glow_catalog as catalog
from ml.eval.bge import scenarios as sc

CENTER = (120.0, 100.0)
TARGET = np.array([120.0, 100.0])
ANCHORS = np.array(
    [
        (22.0, 30.0),
        (91.0, 32.0),
        (180.0, 30.0),
        (219.0, 79.0),
        (41.0, 122.0),
        (200.0, 125.0),
        (29.0, 166.0),
        (108.0, 172.0),
        (214.0, 166.0),
    ]
)
SHARP = np.vstack([ANCHORS, TARGET])
PARAMETERS = [(1.0001, -0.001, 2.0, -1.0), (0.9994, 0.002, 28.0, 2.0)]
PRIORS = np.array([[1.6, -0.6], [27.5, 2.4]])


def positions():
    broad = tuple(catalog._project(SHARP, CENTER, p) for p in PARAMETERS)
    candidates = tuple(epoch[-1] for epoch in broad)
    return broad, candidates


def test_target_is_excluded_from_registration_and_missing_match_abstains():
    science, candidate = positions()
    sharp_without_target = SHARP[:-1]
    supported = catalog.corroborate(SHARP, science, candidate, PRIORS, CENTER)
    absent = catalog.corroborate(sharp_without_target, science, candidate, PRIORS, CENTER)
    assert supported.accepted and supported.match == (len(SHARP) - 1,) * 2
    assert absent.reason == "no_compact_match"
    assert supported.registration[0] == absent.registration[0]


def test_masked_first_target_does_not_need_a_measured_pupil():
    science, candidate = positions()
    confirmed = catalog.corroborate(
        SHARP, (science[0][:-1], science[1]), (None, candidate[-1]), PRIORS, CENTER
    )
    assert confirmed.accepted and confirmed.match == (len(SHARP) - 1,)
    assert all(r.holdout_count >= catalog.MIN_HOLDOUT_ANCHORS for r in confirmed.registration)


def test_neighbor_makes_compact_match_ambiguous():
    science, candidate = positions()
    close = np.vstack([SHARP, TARGET + [3.5, 0.0]])
    decision = catalog.corroborate(close, science, candidate, PRIORS, CENTER)
    assert decision.reason == "ambiguous_compact_match"


def test_heldout_anchor_disagreement_abstains():
    science, candidate = positions()
    first = science[0].copy()
    i = np.lexsort((ANCHORS[:, 0], ANCHORS[:, 1]))[1]
    first[i] += [1.75, 0]
    decision = catalog.corroborate(SHARP, (first, science[1]), candidate, PRIORS, CENTER)
    assert decision.reason == "heldout_anchor_disagreement"
    assert decision.registration[0].max_holdout_error_px > catalog.HOLDOUT_RESIDUAL_PX


def test_few_anchors_and_extrapolation_abstain():
    science, candidate = positions()
    few = catalog.corroborate(SHARP[:4], science, candidate, PRIORS, CENTER)
    assert few.reason == "insufficient_other_anchors"
    assert not catalog.inside_footprint(ANCHORS[ANCHORS[:, 1] < 100], TARGET)


def test_sharp_catalog_measures_independent_image_and_rejects_faint_and_masked_peaks():
    truth = ((24.4, 25.1, 3600.0), (59.2, 60.6, 3300.0), (39.0, 53.0, 20.0))
    psf = {"model": "moffat", "fwhm_px": 2.7, "beta": 3.5}
    signal, _ = sc.add_stars((90, 90), [(x, y, f, psf) for x, y, f in truth])
    image = 1000.0 + signal + np.random.default_rng(429).normal(0.0, 5.0, signal.shape)
    bad = np.zeros_like(image, dtype=bool)
    bad[60, 59] = True
    found = catalog.detect_sharp(image, bad)
    assert found.shape == (1, 2)
    np.testing.assert_allclose(found[0], truth[0][:2], atol=0.13, rtol=0)


def test_footprint_rejects_lines_edges_and_insufficient_interior_margin():
    line = np.array([[-30.0, 0.0], [0.0, 0.0], [30.0, 0.0]])
    origin = np.array([0.0, 0.0])
    assert not catalog.inside_footprint(line, origin)
    box = np.array([[-6.0, -6.0], [6.0, -6.0], [6.0, 6.0], [-6.0, 6.0]])
    assert not catalog.inside_footprint(box, [6.0, 0.0])
    assert not catalog.inside_footprint(box, [5.0, 0.0])
    assert catalog.inside_footprint(box, origin)


def test_fitted_hull_can_exclude_a_target_inside_the_prior_hull():
    ref = np.array([(x, y) for x in (0.0, 100.0, 200.0) for y in (0.0, 100.0, 200.0)])
    # The candidate is just outside the fitted left edge (x = 2).
    result = catalog.register(
        ref, ref + [2.0, 0.0], center=(100.0, 100.0), prior=(0.0, 0.0), exclude_at=np.array([1.5, 50.0])
    )
    assert result.reason == "target_outside_anchor_footprint"


def test_link_envelope_covers_rotation_scale_and_prior_at_field_edge():
    angle = 0.0079
    a = np.linspace(0.0, 2 * np.pi, num=12, endpoint=False)
    ref = 340.0 * np.column_stack((np.cos(a), np.sin(a))) + CENTER
    obs = catalog._project(ref, CENTER, (1.0039 * np.cos(angle), 1.0039 * np.sin(angle), 2.4, 0.0))
    assert np.max(np.linalg.norm(obs - ref, axis=1)) > 4.0
    result = catalog.register(ref, obs, center=CENTER, prior=(0.0, 0.0), exclude_at=TARGET)
    assert result.reason == "registered" and result.training_count + result.holdout_count == len(ref)
