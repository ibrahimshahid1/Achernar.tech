from datetime import datetime, timedelta
from dataclasses import replace
import hashlib

import numpy as np
import pytest
import torch

from ml.eval import coc_sensor_texture as texture, coc_sky_report as sky
from ml.eval import coc_release_audit as audit


def test_feature_gating_and_region(monkeypatch):
    monkeypatch.setitem(sky.REGISTERED_AREA, ("public", "mask"), hashlib.sha256(bytes([1]) * 128**2).hexdigest())
    rng = torch.Generator().manual_seed(3)
    rgb = torch.rand(3, 128, 128, generator=rng)*.6+.2
    now = sky.base.Exposure("b", "public", "mask", datetime(2018, 7, 1, 6, 30), rgb)
    prior = replace(now, identifier="a", captured=now.captured-timedelta(seconds=72),
                    rgb=rgb+torch.randn(rgb.shape, generator=rng)*.038)
    roi = sky.CameraMask("public", "mask", torch.ones(128, 128, dtype=torch.bool))

    def stamp(x):
        return sky.evidence.Capture(x.identifier, x.camera, x.geometry, x.captured.isoformat(),
                                    sky.evidence.pixels(x.rgb))

    link = sky.evidence.Link(stamp(now), stamp(prior))
    current = texture.image_features(now, None, None, roi)
    for prev, expected in ((None, None), (prior, "wrong"), (replace(prior, camera="other"), "a"),
                           (replace(prior, rgb=rgb), "a")):
        row = texture.image_features(now, prev, expected, roi, link)
        assert row["persistence"] is None and row["appearance"] == current["appearance"]
    assert texture.image_features(now, prior, "a", roi)["status"] == "unverified_payload"
    live = texture.image_features(now, prior, "a", roi, link)
    assert live["status"] == "paired" and len(live["persistence"]) == 4
    assert np.isfinite(live["persistence"]).all()
    assert live["appearance"] == current["appearance"]
    for mask in (roi.active.float(), roi.active & False, torch.eye(128, dtype=torch.bool)):
        with pytest.raises(ValueError):
            texture.image_features(now, prior, "a", replace(roi, active=mask), link)


def test_texture_trial_does_not_learn_from_outer_fold():
    def rows(name):
        return [dict(name=f"{name}-{i}", group=name, x=np.array([.2, .9, i*.01]),
                     gate=["low", "high", "ambiguous"][i % 3]) for i in range(48)]

    train, test = rows("training"), rows("test")
    features = {r["name"]: dict(appearance=[.3]*6, persistence=[.2]*4 if i % 2 else None)
                for i, r in enumerate(train+test)}
    actual, before = texture.trial(train, test, features, 17, 0)
    with pytest.raises(ValueError, match="overlap"):
        texture.trial(train, train, features, 17, 0)
    for row in test:
        row["gate"] = "ambiguous"
    other, after = texture.trial(train, test, features, 17, 0)
    assert before == after
    assert [r["scores"] for r in actual] == [r["scores"] for r in other]
    assert all(r["scores"]["persistence"] == r["scores"]["appearance"] for r in other[::2])
    assert len({sum(k in r["matched"] for r in other) for k in texture.ARMS}) == 1
    # Missing training positives in the eligible subset must not suppress
    # the fit for the remainder or use unpaired persistence values.
    for r in train:
        if r["gate"] == "high":
            features[r["name"]]["persistence"] = None
    result, spec = texture.trial(train, test, features, 17, 0)
    assert spec["fits"]["persistence"] is None
    assert all(r["scores"]["persistence"] == r["scores"]["appearance"] for r in result)


def test_screen_cannot_enable_or_change_a_report():
    v = dict(support=120, visible=114, blocked=6, cloud=29, different=28, uncertain=15)
    row = dict(camera=v, report=sky.report(v), history="paired")
    flags = dict(scores={k: .05 for k in texture.ARMS}, flagged=[])
    spec = dict(cuts={k: .25 for k in texture.ARMS})
    assert audit.apply(row, flags, spec) == list(audit.POLICIES)
    flags["scores"]["persistence"] = .35
    with pytest.raises(ValueError):
        audit.apply(row, flags, spec)
    flags["flagged"] = ["persistence"]
    assert audit.apply(row, flags, spec) == list(audit.POLICIES[1:-1])
    v["different"] += 1
    row["report"] = sky.report(v)
    assert audit.apply(row, flags, spec) == []
    obstructed = dict(v, visible=78, blocked=42)
    skipped = dict(camera=obstructed, report=sky.report(obstructed))
    assert audit.apply(skipped, dict(scores=None), spec) == []
    with pytest.raises(ValueError, match="already blocked"):
        audit.apply(skipped, flags, spec)
    with pytest.raises(ValueError, match="Duplicate"):
        audit.index([dict(seed=17, name="a")]*2)


def test_bad_counts_share_the_exposure_and_keep_no_sky_cases():
    def sample(seed, y):
        return dict(name="one", seed=seed, group="d", camera=(4, y, 10), history="paired",
                    counts=[3, 3, 0], support=10, gate="ambiguous", kept=["screen", "margin"])

    a, b = sample(17, 0), sample(18, 10)
    blank = dict(sample(17, 2), name="blank", counts=[0, 0, 5], gate="high")
    result = audit.summarize([a, b, blank])
    assert result["reports"]["screen"]["certain_bad"] == 3
    assert result["reports"]["screen"]["high_images"] == 1
    assert result["mae_change"]["screen"]["images"] == 1
    assert result["mae_change"]["screen"]["unknown_visible"] == 1
    with pytest.raises(ValueError, match="Different truth"):
        audit.summarize([a, dict(b, counts=[4, 4, 0])])
    assert audit.summarize([])["reports"]["screen"]["reports"] == 0


def review_model(n, logit=0.):
    return dict(model=dict(center=[0.]*n, scale=[1.]*n, coef=[logit]+[0.]*n))


def test_calibration_fails_closed_and_repeat_only_suppresses_percentage():
    from ml.eval import coc_reviewed_sky as guarded

    v = dict(support=120, visible=120, blocked=0, cloud=30, different=0, uncertain=12,
             rgb_features=[.1, .2, 0.])
    spec = dict(fits=dict(appearance=review_model(9), persistence=review_model(13, 3.)),
                cuts=dict(persistence=.6))
    f = dict(appearance=[.1]*6, status="missing", persistence=None)
    d = guarded.decision(v, f, f["status"], spec)
    assert d["estimate"] == .25 and d["screen"]["model"] == "appearance"
    paired = dict(f, status="paired", persistence=[.1]*4)
    assert guarded.decision(v, paired, "paired", spec)["abstain"] == ["obstruction_review"]
    assert guarded.decision(v, f, "paired", spec)["abstain"] == ["unavailable_review_model"]
    for status in guarded.REPEATS:
        result = guarded.decision(v, dict(f, status=status), status, spec)
        assert result["abstain"] == ["suspected_repeat"] and result["estimate"] is None
    for broken in (None, {}, dict(spec, cuts=dict(persistence=float("nan")))):
        assert guarded.decision(v, f, "missing", broken)["abstain"] == ["unavailable_review_model"]
    assert guarded.decision(None, None, "missing", spec)["abstain"] == ["missing_geometry"]
    cutoff = guarded.decision(dict(v, blocked=37, visible=83), None, "missing", None)
    assert cutoff["screen"] is None and cutoff["abstain"] == ["obstruction"]


def test_no_trusted_link_preserves_single_image_classification(monkeypatch):
    monkeypatch.setitem(sky.REGISTERED_AREA, ("a", "mask"), hashlib.sha256(bytes([1]) * 128**2).hexdigest())
    from ml.eval import coc_reviewed_sky as guarded

    class Model(torch.nn.Module):
        def forward(self, x):
            out = torch.zeros_like(x)
            out[:, 1] = 4.
            return out

    rgb = torch.rand(3, 128, 128, generator=torch.Generator().manual_seed(217))
    now = sky.base.Exposure("two", "a", "mask", datetime(2022, 1, 1, 5, 50), rgb)
    prior = replace(now, identifier="one", captured=now.captured - timedelta(minutes=1))
    roi = sky.CameraMask("a", "mask", torch.ones_like(rgb[0], dtype=torch.bool))
    spec = dict(fits=dict(appearance=review_model(9), persistence=None), cuts=dict(persistence=.8))
    labels, a = guarded.classify(Model().eval(), None, now, roi, spec)
    same, b = guarded.classify(Model().eval(), None, now, roi, spec, prior, predecessor_id="one")
    assert torch.equal(labels, same) and a["report"]["estimate"] == 1
    assert b["method"] == "rgb" and b["report"] == a["report"]
    assert b["history"] == "unverified_payload"
    def stamp(x):
        return sky.evidence.Capture(x.identifier, x.camera, x.geometry, x.captured.isoformat(),
                                    sky.evidence.pixels(x.rgb))
    _, c = guarded.classify(Model().eval(), None, now, roi, spec, prior, predecessor_id="one",
                            link=sky.evidence.Link(stamp(now), stamp(prior)))
    assert c["report"]["abstain"] == ["suspected_repeat"]
    assert b["report"]["runtime_eligible"] is False
