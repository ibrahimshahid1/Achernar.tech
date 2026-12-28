from dataclasses import replace
from datetime import datetime, timedelta, timezone

import hashlib
import io

from PIL import Image
import numpy as np
import pytest
import torch

from ml.eval import coc_guarded as base, coc_motion as motion, coc_sky_report as sky


def bind(now, prior):
    def capture(f):
        return sky.evidence.Capture(f.identifier, f.camera, f.geometry, f.captured.isoformat(),
                                    sky.evidence.pixels(f.rgb))
    return sky.evidence.Link(capture(now), capture(prior))


@pytest.fixture
def pair(monkeypatch):
    monkeypatch.setitem(sky.REGISTERED_AREA, ("a", "roi"), hashlib.sha256(bytes([1]) * 128**2).hexdigest())
    rng = torch.Generator().manual_seed(123)
    x = torch.rand(3, 128, 128, generator=rng)*.6+.2
    now = base.Exposure("two", "a", "roi", datetime(2026, 1, 2, 12, 0), x)
    # Broad brightness gradient evolves between exposures. Noise alone is
    # intentionally insufficient evidence for an independent predecessor.
    cloud = torch.linspace(-.08, .08, 128)[None, :, None]
    prior = replace(now, identifier="one", captured=now.captured-timedelta(seconds=60),
                    rgb=x+cloud+torch.randn(x.shape, generator=rng)*.023)
    return now, prior, sky.CameraMask("a", "roi", torch.ones(128, 128, dtype=torch.bool))


def test_history_checks(pair):
    now, prior, _ = pair
    assert sky.reason(now, prior, "one") == "paired"
    assert sky.reason(now, None, "one") == "missing"
    assert sky.reason(now, prior, None) == "unverified_order"
    assert sky.reason(now, prior, "past") == "unverified_order"
    assert sky.reason(now, replace(prior, camera="b"), "one") == "incompatible_camera"
    assert sky.reason(now, replace(prior, geometry="other"), "one") == "incompatible_camera"
    assert sky.reason(now, replace(prior, rgb=now.rgb.clone()), "one") == "duplicate"
    assert sky.reason(now, replace(prior, rgb=now.rgb+.01), "one") == "near_duplicate"
    noise = torch.randn(now.rgb.shape, generator=torch.Generator().manual_seed(11))*.012
    assert sky.reason(now, replace(prior, rgb=now.rgb+noise), "one") == "near_duplicate"
    assert sky.reason(now, replace(prior, rgb=torch.zeros(3, 5, 5)), "one") == "invalid_history"
    for delay in (-5, 0, .4, 1501):
        assert sky.reason(now, replace(prior, captured=now.captured-timedelta(seconds=delay)), "one") == "invalid_age"
    for stamp in (prior.captured-timedelta(days=1), prior.captured.replace(tzinfo=timezone.utc), None):
        assert sky.reason(now, replace(prior, captured=stamp), "one") == "incompatible_clock"


def test_motion_and_inadequate_evidence(pair):
    now, prior, _ = pair
    moved = dict(motion.scenarios(prior.rgb[None]))
    for kind in ("horizontal", "diagonal", "interior"):
        result = sky.reason(now, replace(prior, rgb=moved[kind][0]), "one")
        assert result == ("core_misaligned" if kind == "interior" else "misaligned")
    assert sky.reason(now, replace(prior, rgb=torch.flip(prior.rgb, [-1])), "one") == "unverified_alignment"
    black = replace(now, rgb=torch.zeros_like(now.rgb))
    assert sky.reason(black, prior, "one") == "insufficient_pixels"


class RGB(torch.nn.Module):
    def forward(self, image):
        result = torch.zeros_like(image)
        result[:, 0] = 4
        result[:, 2, :16] = 8
        return result


class Head(torch.nn.Module):
    temporal = True

    def __init__(self, mode="cloud"):
        super().__init__()
        self.mode = mode

    def forward(self, x):
        if self.mode == "raise":
            raise RuntimeError("temporal unavailable")
        z = torch.zeros_like(x[..., :3])
        z[..., 1] = 4
        z[..., 2] = 100
        if self.mode == "bad":
            z[..., 0] = float("nan")
        if self.mode == "wrong":
            z = z[..., :2]
        return z


def test_obstruction_is_always_original_and_disagreement_declines(pair):
    now, prior, roi = pair
    model, head = RGB().eval(), Head().eval()
    current, initial = sky.classify(model, head, now, roi)
    combined, paired = sky.classify(model, head, now, roi, prior, predecessor_id="one", link=bind(now, prior))
    assert torch.equal(current == 2, combined == 2)
    assert (current[current != 2] == 0).all() and (combined[combined != 2] == 1).all()
    assert initial["report"]["estimate"] == 0 and initial["history"] == "missing"
    assert paired["report"]["estimate"] is None
    assert paired["report"]["abstain"] == ["history_disagreement"]
    assert paired["camera"]["sensitivity"] == [1, 1]
    assert not paired["report"]["runtime_eligible"]


def test_broken_history_never_breaks_single_frame(pair):
    now, prior, roi = pair
    model = RGB().eval()
    single, initial = sky.classify(model, None, now, roi)
    for mode in ("raise", "bad", "wrong", None):
        labels, trace = sky.classify(model, Head(mode).eval() if mode else None,
                                     now, roi, prior, predecessor_id="one", link=bind(now, prior))
        assert torch.equal(single, labels) and trace["history"] != "paired"
        assert trace["report"] == initial["report"]
    with pytest.raises(ValueError):
        sky.classify(model, None, replace(now, rgb=now.rgb*float("nan")), roi)


def test_optional_current_head_does_not_receive_the_prior(pair):
    now, prior, roi = pair
    head = Head().eval()
    head.temporal = False
    model = RGB().eval()
    labels, trace = sky.classify(model, None, now, roi, prior, predecessor_id="one", link=bind(now, prior), current_head=head)
    assert trace["method"] == "current" and trace["history"] == "unavailable_head"
    assert trace["report"]["estimate"] == 1
    missing, _ = sky.classify(model, None, now, roi, current_head=head)
    assert torch.equal(labels, missing)
    head.mode = "bad"
    fallback, result = sky.classify(model, None, now, roi, current_head=head)
    assert result["method"] == "rgb" and result["report"]["estimate"] == 0
    assert torch.equal(fallback == 2, labels == 2)


def test_unknown_area_never_gives_percentage(pair):
    now, prior, roi = pair
    swapped = roi.active.clone()
    swapped[1, 1] = False
    for bad in (None, replace(roi, camera="other"), replace(roi, geometry=""),
                replace(roi, active=~roi.active), replace(roi, active=roi.active.float()),
                replace(roi, active=swapped)):
        _, d = sky.classify(RGB().eval(), Head().eval(), now, bad, prior, predecessor_id="one", link=bind(now, prior))
        assert d["history"] == "unverified_geometry"
        assert d["camera"] is None and d["report"]["estimate"] is None
        assert d["report"]["abstain"] == ["missing_geometry"]


def test_cutoffs_and_ambiguity(pair):
    _, _, roi = pair
    active = roi.active.clone()
    active[10:] = False
    original = torch.zeros(3, 128, 128)
    original[0] = 3
    original[2, :3] = 5
    routed = original.clone()
    routed[0, 3:5] = 0
    v = sky.measure(original, routed, active)
    assert v["sensitivity"] == pytest.approx([0, 2/7])
    assert sky.report(v)["abstain"] == ["low_margin"]
    v = sky.measure(original, original, active)
    assert sky.report(v)["estimate"] == 0.
    assert sky.report(v, review=True)["abstain"] == ["obstruction_review"]
    original[2, 3, 0] = 5
    assert sky.report(sky.measure(original, original, active))["abstain"] == ["obstruction"]
    original[2] = 5
    assert sky.report(sky.measure(original, original, active))["estimate"] is None
    with pytest.raises(ValueError):
        sky.measure(original, routed, np.ones((10, 10)))


def test_missing_or_stale_payload_never_enables_history(pair):
    now, prior, roi = pair
    a = bind(now, prior)
    for stale in (replace(prior, rgb=now.rgb), replace(prior, rgb=now.rgb + .01)):
        assert sky.verified_reason(now, stale, "one", a) == "unverified_payload"
        assert sky.verified_reason(now, stale, "one", bind(now, stale)) in ("duplicate", "near_duplicate")
    model, head = RGB().eval(), Head().eval()
    expected, _ = sky.classify(model, None, now, roi)
    for link in (None, replace(a, previous=None), replace(a, now=replace(a.now, camera="b")),
                 replace(a, previous=replace(a.previous, pixel_digest="")),
                 replace(a, now=replace(a.now, timestamp=prior.captured.isoformat()))):
        labels, report = sky.classify(model, head, now, roi, prior, predecessor_id="one", link=link)
        assert report["history"] == "unverified_payload" and torch.equal(labels, expected)
    stale = replace(prior, rgb=prior.rgb.clone())
    stale.rgb[0, 7, 2] += .001
    assert sky.verified_reason(now, stale, "one", a) == "unverified_payload"
    assert sky.verified_reason(now, replace(prior, captured=prior.captured+timedelta(seconds=2)),
                               "one", a) == "unverified_payload"


def test_verified_camera_decode_binds_source_bytes(pair):
    now, _, _ = pair
    png = io.BytesIO()
    data = np.random.default_rng(971).integers(0, 255, (512, 512, 3), dtype=np.uint8)
    Image.fromarray(data).save(png, format="PNG")
    blob = png.getvalue()
    digest = hashlib.sha256(blob).hexdigest()
    receipt = sky.evidence.Capture.from_index("two", "a", "roi", now.captured, blob, digest)
    decoded = sky.evidence.decode(blob, digest)
    assert receipt.matches(replace(now, rgb=decoded))
    with pytest.raises(ValueError, match="Unverified"):
        sky.evidence.decode(blob+b"x", digest)
    with pytest.raises(ValueError, match="512"):
        other = io.BytesIO()
        Image.new("RGB", (128, 128)).save(other, format="PNG")
        raw = other.getvalue()
        sky.evidence.decode(raw, hashlib.sha256(raw).hexdigest())


def test_altered_copies_and_low_support(pair):
    now, prior, _ = pair
    u = now.rgb
    for x in (.82*u+.065, u.pow(.75), u+.04*torch.linspace(-1, 1, 128),
              torch.lerp(u, motion.translate(u, 1, 0), .45)):
        assert sky.reason(now, replace(prior, rgb=x), "one") != "paired"
    assert sky.evidence.response_distance(u, .82*u+.065) < 1.5
    assert sky.evidence.response_distance(u, prior.rgb) > 1.5
    assert sky.evidence.response_distance(u, torch.ones_like(u)) is None
