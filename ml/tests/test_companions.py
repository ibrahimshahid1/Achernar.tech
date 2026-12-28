"""Regression tests for offline, same-estimator companion measurements."""

import numpy as np
import pytest
from scipy.special import ndtr

from ml.eval.bge import companion_photometry as photo
from ml.eval.bge import companion_rescue
from ml.eval.bge import companion_study
from ml.eval.bge import companions


def _image(radius, ratios=(1.0, 0.25), shift=0.0, seed=14):
    y, x = np.indices((148, 160))
    image = 800.0 + 0.16 * (x - 80) - 0.25 * (y - 74)
    rows = []
    truth = []
    for i, ratio in enumerate(ratios):
        cx, cy = 70.2 + 20.3 * i + shift, 72.5 + 8.1 * i
        d = np.hypot(x - cx, y - cy)
        stamp = ndtr((radius - d) / 1.2) - ndtr((0.32 * radius - d) / 1.2)
        stamp *= 420000.0 / stamp.sum() * ratio
        image += stamp
        rows.append(dict(x=cx, y=cy, r=radius, hfr_px=0.70 * radius))
        order = np.argsort(d.ravel())
        cumulative = np.cumsum(stamp.ravel()[order])
        truth.append((float(stamp.sum()), float(d.ravel()[order[np.searchsorted(cumulative, cumulative[-1] / 2)]])))
    image += np.random.default_rng(seed).normal(0, 10.0, image.shape)
    return image.astype(np.float32), rows, truth


def _exposure(image, rows, bad=None):
    return companions.Exposure(image, np.zeros(image.shape, dtype=bool) if bad is None else bad, rows, [])


def test_fixed_center_flux_and_hfr_use_both_profiles():
    image, rows, truth = _image(27)
    result = photo.fit_pair(image, np.zeros(image.shape, dtype=bool), 10.0,
                           [(p["x"], p["y"], p["r"]) for p in rows])
    assert result.reason is None
    for profile, (flux, hfr) in zip(result.profiles, truth, strict=True):
        assert profile.flux_adu == pytest.approx(flux, rel=0.03)
        assert profile.hfr_px == pytest.approx(hfr, abs=0.3)


def test_outer_rim_refinement_corrects_a_blended_companion_center():
    image, rows, _ = _image(32, ratios=(1.0, 0.35))
    centers = [(p["x"], p["y"], p["r"]) for p in rows]
    x, y, radius = centers[1]
    centers[1] = (x + 2.05, y, radius)
    bad = np.zeros(image.shape, dtype=bool)
    result = photo.fit_pair(image, bad, 10.0, centers)
    assert result.reason is None
    assert result.centers[1][0] == pytest.approx(x, abs=0.55)


def test_missing_detection_recovers_only_after_measurement_in_both_images():
    a, left, _ = _image(25)
    b, right, truth = _image(29, shift=0.55, seed=15)
    result = companions.compare(_exposure(a, left), _exposure(b, right[:1]))
    assert result.pairs[0]["decision"] == "accepted"
    assert len(result.votes()[1]) == 2
    added = result.catalogues[1][1]
    assert added["transferred"]
    assert added["x"] == pytest.approx(right[1]["x"])
    assert added["flux_adu"] == pytest.approx(truth[1][0], rel=0.03)
    assert added["hfr_px"] == pytest.approx(truth[1][1], abs=0.3)
    assert left[0]["hfr_px"] == 17.5


def test_dimming_and_masked_partner_do_not_add_a_measurement():
    a, left, _ = _image(25)
    b, right, _ = _image(29, ratios=(1.0, 0.13), seed=15)
    result = companions.compare(_exposure(a, left), _exposure(b, right[:1]))
    assert result.pairs[0]["decision"] == "flux_disagreement"
    assert result.catalogues == (left, right[:1])
    assert result.votes() == ([], [])

    bad = np.zeros(b.shape, dtype=bool)
    bad[round(right[1]["y"]), round(right[1]["x"])] = True
    result = companions.compare(_exposure(a, left), _exposure(b, right[:1], bad))
    assert result.pairs[0]["fit_reasons"] == [None, "footprint"]
    assert result.catalogues == (left, right[:1])
    assert result.votes() == (left[:1], right[:1])
    assert result.votes(strict=True) == ([], [])


def test_geometric_candidate_alone_does_not_support_absent_flux():
    a, left, _ = _image(25)
    b, right, _ = _image(29, ratios=(1.0, 0.0), seed=15)
    result = companions.compare(_exposure(a, left), _exposure(b, right[:1]))
    assert result.pairs[0]["fit_reasons"] == [None, "profile"]
    assert result.catalogues == (left, right[:1])


def test_three_close_centers_do_not_admit_an_isolated_doublet():
    a, left, _ = _image(25)
    triplet = [*left, dict(left[0], x=108.0)]
    result = companions.compare(_exposure(a, triplet), _exposure(a, triplet))
    assert result.catalogues == (triplet, triplet)
    assert not result.pairs


def test_finite_image_samples_are_required_under_either_aperture():
    a, left, _ = _image(25)
    a[75, 77] = np.nan
    b, right, _ = _image(29, seed=16)
    result = companions.compare(_exposure(a, left), _exposure(b, right))
    assert result.pairs[0]["fit_reasons"] == ["footprint", None]
    assert result.catalogues == (left, right)


def test_ambiguous_station_association_cannot_vote_or_seed_a_partner():
    a, left, _ = _image(25)
    b, right, _ = _image(29, seed=16)
    overlap = [*right, dict(right[0], x=right[0]["x"] + 0.3)]
    result = companions.compare(_exposure(a, left), _exposure(b, overlap))
    assert result.pairs == [dict(decision="ambiguous_station_link", indices=[[0], [0, 2]])]
    assert result.votes() == (left[1:], right[1:])


def test_symmetric_widths_requires_the_same_linked_pair_at_both_stations():
    a, left, _ = _image(25)
    b, right, _ = _image(29, seed=16)
    before = [dict(q, group=2, hfr_px=q["hfr_px"] + 0.4) for q in left]
    after = [dict(q, group=2, hfr_px=q["hfr_px"] + 0.4) for q in right]
    first = companions.Exposure(a, np.zeros(a.shape, dtype=bool), left, before)
    second = companions.Exposure(b, np.zeros(b.shape, dtype=bool), right, after)
    updated = companions.symmetric_widths((first, second))
    assert [[q["hfr_px"] for q in rows] for rows in updated] == [
        [q["hfr_px"] for q in before], [q["hfr_px"] for q in after]
    ]
    assert companions.symmetric_widths((first, _exposure(b, right))) == (left, right)


def test_archived_close_blend_with_a_miscentered_vote_is_corrected():
    first, _, second = companion_study.pc.study.varied(1726462102, 33, 34, 0.35, 1.0)
    results = companion_study.compare_frames(
        first, second, companion_study._exposure(first), companion_study._exposure(second),
        True, set(range(1, 12, 2)),
    )["methods"]
    assert results["published"]["change"]["uncertain"] == 1
    forced = results["forced"]["change"]
    assert forced["uncertain"] == 0
    assert forced["magnitude_verified"] == 1
    assert forced["shift_px"] == pytest.approx(forced["truth_shift_px"], abs=0.08)


@pytest.mark.parametrize(
    "seed,index,radius,ratio,distance,expected",
    [
        (1726462102, 30, 34, 0.35, 0.45, "rescued_missing_estimate"),
        (1726462102, 33, 34, 0.35, 1.0, "estimates_agree"),
        (1726463101, 13, 26, 1.0, 0.65, "replaced_disagreement"),
    ],
)
def test_rescue_selector_checks_pair_and_conventional_evidence(seed, index, radius, ratio, distance, expected):
    first, _, second = companion_study.pc.study.varied(seed, index, radius, ratio, distance)
    exposures = [companion_study._exposure(f) for f in (first, second)]
    selection = companion_rescue.select(*exposures)
    assert selection.reason == expected
    if expected == "estimates_agree":
        assert selection.votes == tuple(
            companion_study.prior.paired_widths(e.supplemented(), e.joint) for e in exposures
        )
    else:
        assert selection.supporting_pairs >= 3


def test_rescue_keeps_supported_small_change_without_a_paired_fit():
    a, left, _ = _image(25)
    b, right, _ = _image(25, seed=16)
    for rows in (left, right):
        rows.append(dict(rows[0], x=110.0))
    selection = companion_rescue.select(_exposure(a, left), _exposure(b, right))
    assert selection.reason == "published_small_change"
    assert selection.votes == (left, right)


def test_wide_repeat_layout_preserves_full_rendered_pupils_at_every_station():
    frames = list(companion_study.images(1726471201, 74, 34, 0.12, 3.0, varied=True))
    assert len(frames) == 5
    assert all(len(f.sources) == 12 for f in frames)
