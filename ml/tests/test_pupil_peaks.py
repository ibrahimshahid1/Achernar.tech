"""Synthetic scale conflicts are diagnostics, not extra focus stars."""

import numpy as np
import pytest

from ml.eval.bge import pupil_peaks as pp


def fixture(kind):
    f = pp.render(1726443253, 0.77, 0.045, kind)
    mask = pp.python_methods.variant_unusable_mask(f.image, f.masks)
    return f, mask


def test_detects_compact_residuals_and_guards_unusable_support():
    f, bad = fixture("mixed")
    found = pp.candidates(f.image, bad)
    assert pp.score(found, f.sources[7:])["within10"] == 3
    p = found[0]
    bad[round(p["y"]), round(p["x"])] = True
    left = pp.candidates(f.image, bad)
    assert len(left) == 2
    assert all(np.hypot(q["x"] - p["x"], q["y"] - p["y"]) > 2 for q in left)
    with pytest.raises(ValueError, match="geometry"):
        pp.inspect_peak(f.image, bad, dict(x=60.0, y=60.0, r=0.0))


def test_identity_not_inferred_from_the_compact_profile():
    f, bad = fixture("mixed")
    sky, masked = fixture("knots")
    assert f.input_hashes() == sky.input_hashes() and len(sky.sources) == 7
    assert pp.candidates(sky.image, masked) == pp.candidates(f.image, bad)
    for kind in ("pupils", "impulses"):
        control, mask = fixture(kind)
        assert pp.candidates(control.image, mask) == []


def test_reference_uses_other_pupils_for_bright_center_only():
    from ml.eval.bge import pupil_reference as ref

    f = pp.render(1726443253, 0.08, 0.045, "mixed")
    bad = pp.python_methods.variant_unusable_mask(f.image, f.masks)
    a = pp.candidates(f.image, bad)
    assert a == []
    targets = f.sources[7:]
    b = ref.screen(f.image, bad, a)
    assert pp.score(b, targets)["within10"] == 3
    assert all(p["peers"] >= 3 for p in b)
    # Remove two of four reference sites with a mask over each interior.
    peers = [f.sources[i] for i in (1, 2)]
    for p in peers:
        bad[round(p.y), round(p.x)] = True
    assert ref.screen(f.image, bad, a) == []


def test_center_without_independent_support_is_blocked():
    from ml.eval.bge import pupil_reference as ref

    blank = np.ones((96, 96))
    bad = np.zeros_like(blank, dtype=bool)
    items = [dict(x=48.0, y=48.0, rim=[48.0, 48.0, 20.0]), dict(x=56.0, y=48.0, rim=[48.0, 48.0, 20.0])]
    assert ref.screen(blank, bad, items) == items[1:]
    assert len(items) == 2
