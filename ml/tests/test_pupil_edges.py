"""Overlap, bad support, identity and preservation checks for doublets."""

from dataclasses import replace

import numpy as np
import pytest

from ml.eval.bge import pupil_blends as study
from ml.eval.bge import pupil_companions as combo
from ml.eval.bge import pupil_edges as edges
from ml.eval.bge import pupil_pairs as pairs


def test_faint_member_and_masked_aperture():
    frame = next(pairs.images(1726443001, 1, 26, 0.35, 0.65))
    result = combo.audit(frame, "pair")
    before, after = result["radial"], result["supplemented"]
    assert study.assess(before)["precise"] == 0
    assert study.assess(after)["precise"] == 6
    assert after["raw"][: len(before["raw"])] == before["raw"]
    mask = study.pm.variant_unusable_mask(frame.image, frame.masks)
    star = frame.sources[1]
    mask[round(star.y), round(star.x)] = True
    found, _ = edges.detect(frame.image, mask)
    assert len(found) >= 8 and 1 not in study.study.audit(frame, found)["ids"]
    with pytest.raises(ValueError, match="Development"):
        combo.audit(replace(frame, metadata={"split": "reserved"}), "pair")


def test_unusable_image_and_singular_doublet():
    flat = np.zeros((175, 179))
    bad = np.zeros_like(flat, dtype=bool)
    for data in (flat, flat + np.nan, flat + 2):
        assert edges.detect(data, bad) == ([], 0)
    with pytest.raises(ValueError, match="mask"):
        edges.detect(flat, flat)
    assert edges._profiles(flat, bad, 1, [(87, 86, 26, 64)] * 2) == []
    assert list(edges._groups([(20, 20, 21, 62), (50, 20, 21, 62), (92, 20, 21, 62)])) == []


def test_two_profile_fit_is_invariant_to_a_local_plane():
    frame = next(pairs.images(1726443001, 1, 26, 0.35, 0.65))
    data = frame.image.astype(float)
    bad = np.zeros_like(data, dtype=bool)
    group = [(p.x, p.y, 26.0, 54) for p in frame.sources[:2]]
    y, x = np.indices(data.shape)
    fit = edges._profiles(data, bad, 10.0, group)
    ramp = edges._profiles(data + 2.13 * x - 1.91 * y + 14.0, bad, 10.0, group)
    assert len(fit) == len(ramp) == 2
    for i, (a, b) in enumerate(zip(fit, ramp, strict=True)):
        assert a["hfr_px"] == pytest.approx(frame.sources[i].hfr_true_px, rel=0.02)
        assert a["hfr_px"] == pytest.approx(b["hfr_px"], abs=1e-8)
    bad[round(group[0][1]), round(group[0][0])] = True
    assert edges._profiles(data, bad, 10.0, group) == []


def test_rejects_ambiguous_neighbors_and_discards_no_existing_star():
    def point(x):
        return dict(x=x, y=56.0, r=26.0, group=2)

    a, b, c = map(point, [0.0, 14.0, 28.0])
    assert combo.supplement([], [a, b, c]) == []
    strict = [point(0.1)]
    assert combo.supplement(strict, [a, b]) == strict + [b]
    for old in ([point(3.0)], [point(0.1), point(0.2)], [dict(point(0.1), r=16.0)]):
        assert combo.supplement(old, [a, b]) == old
    assert combo.supplement([], [a, dict(b, group=1)]) == []
    assert combo.supplement([], [a, point(5.0)]) == []
    assert combo.supplement([], [a, point(52.0)]) == [a, point(52.0)]


def test_direction_requires_identity_and_accurate_hfr():
    def scan(d, ids):
        raw = [dict(x=float(i * 70), y=2.0, hfr_px=17 + d) for i in range(4)]
        return dict(raw=raw, proposed=dict(width=[(i, j, 0.0, 0.0) for i, j in enumerate(ids)]))

    base = scan(0, [1, 2, 3, 4])
    assert combo.verified_change(base, base, False)["decline"] == 1
    assert combo.verified_change(base, scan(2, [1, 2, 3, 4]), True)["verified"] == 1
    crossed = combo.verified_change(base, scan(2, [2, 1, 3, 4]), True)
    assert crossed["correct"] == 1 and crossed["verified"] == 0 and crossed["uncertain"] == 2
    missed = scan(2, [1, 2, 3, 4])
    missed["proposed"]["width"][2] = (2, 3, 1.6, 0.0)
    assert combo.verified_change(base, missed, True)["verified"] == 0
    fake = combo.verified_change(base, scan(2, [1, 2, 3, 4]), False)
    assert fake["false"] == 1 and fake["verified"] == 0
