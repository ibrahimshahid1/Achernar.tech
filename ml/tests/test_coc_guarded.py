from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest
import torch

from ml.eval import coc_guarded as guarded
from ml.eval import coc_integrity as integrity
from ml.eval import coc_obstruction as obstruction
from ml.train import coc_temporal as e7


def pair():
    current = torch.zeros(3, 128, 128)
    current[0] = .5
    current[2, :, 45:75] = 1.
    now = guarded.Exposure("b", "camera", "fixed", datetime(2021, 8, 1, 4), current)
    previous = replace(now, identifier="a", captured=now.captured-timedelta(seconds=300), rgb=current*.75)
    return now, previous


def test_native_original_obstruction_preserved_and_duplicate_bypasses_logits():
    now, earlier = pair()
    model = torch.nn.Identity().eval()
    head = e7.ResidualHead(True).eval()
    with torch.no_grad():
        head.layers[-1].bias[:] = torch.tensor([-2., 1., 5.])
    a, reason = guarded.classify(model, head, now)
    assert reason == "missing" and a.shape == (512, 512)
    b, reason = guarded.classify(model, head, now, earlier, predecessor_id="a")
    assert reason == "paired" and torch.equal(a == 2, b == 2)
    assert torch.all(b[a != 2] == 1) and torch.all(a[a != 2] == 0)
    c, reason = guarded.classify(model, head, now, replace(earlier, rgb=now.rgb.clone()), predecessor_id="a")
    assert reason == "duplicate" and torch.equal(a, c)


def test_history_must_be_immediate_compatible_and_usable():
    now, old = pair()
    assert guarded.eligibility(now, old, None)[0] == "unverified_order"
    assert guarded.eligibility(now, old, "unrelated")[1] == 0
    for attr in (dict(camera="other"), dict(geometry="other"), dict(captured=now.captured),
                 dict(captured=now.captured+timedelta(seconds=1)),
                 dict(captured=now.captured-timedelta(seconds=1501)),
                 dict(rgb=torch.full_like(old.rgb, float("nan"))), dict(rgb=old.rgb.double()),
                 dict(identifier=now.identifier)):
        alt = replace(old, **attr)
        assert guarded.eligibility(now, alt, alt.identifier)[1] == 0
    x = replace(now, captured=now.captured.replace(hour=0))
    assert guarded.eligibility(x, replace(old, captured=x.captured-timedelta(seconds=1)), "a")[1] == 0
    with pytest.raises(ValueError):
        guarded.eligibility(replace(now, rgb=now.rgb*2), old, "a")
    assert guarded.eligibility(now, replace(old, captured=now.captured-timedelta(seconds=1500)), "a")[1] == 1500


def test_obstruction_changes_require_explicit_confirmation():
    # All combinations of original mask, previous-frame decision and both heads.
    i = torch.arange(16)
    mask = [(i & bit) != 0 for bit in (1, 2, 4, 8)]
    orig, prior, a, b = [torch.eye(3)[m.long()*2] for m in mask]
    results = obstruction.decide(orig, prior, a, b, orig, 300)
    for p in results.values():
        assert bool((p == 0).logical_or(p == 2).all())
    assert torch.equal(results["smoothed_mask"], orig.argmax(1))
    assert torch.equal(results["equal_mask"], b.argmax(1))
    assert torch.equal(results["unanimous"] == 2, torch.where(mask[2] == mask[3], mask[2], mask[0]))
    for j in range(16):
        votes = [bool(v[j]) for v in mask[1:]]
        expected = all(votes) or (bool(mask[0][j]) and any(votes))
        assert bool(results["corroborated"][j] == 2) == expected
    for age in (0, -1, 1501):
        for v in obstruction.decide(orig, prior, a, b, orig, age).values():
            assert torch.equal(v, orig.argmax(1))
    with pytest.raises(ValueError):
        obstruction.decide(orig, prior[:-1], a, b, orig, 1)


def test_integrity_is_an_additional_guard_after_metadata():
    now, previous = pair()
    x = torch.rand(now.rgb.shape, generator=torch.Generator().manual_seed(84))*.8+.1
    now = replace(now, rgb=x)
    dim = replace(previous, rgb=x-3/255.)
    obs, reason = integrity.screened_pair(now, dim, "a")
    assert reason == "near_duplicate" and obs[1] is None
    obs, reason = integrity.screened_pair(now, dim, "wrong")
    assert reason == "unverified_order" and obs[1] is None
    obs, reason = integrity.screened_pair(now, previous, "a")
    assert reason == "paired" and obs[1] is previous
    assert integrity.screen(torch.zeros_like(x), x) == "insufficient_pixels"
    with pytest.raises(ValueError):
        integrity.screen(x, x * float("nan"))


def test_reencoding_and_displacement_have_the_declared_support():
    from PIL import Image

    current, past = pair()
    original, previous = current.rgb[None], past.rgb[None]
    native = Image.new("RGB", (512, 512), color=(80, 50, 0))
    trials = dict(integrity.perturbations(original, previous, [native]))
    assert tuple(trials) == integrity.CHALLENGES
    assert trials["genuine"] is previous
    assert all(guarded.valid(t[0]) for t in trials.values())
    assert torch.equal(trials["translated"][..., 1:], previous[..., :-1])
    assert torch.equal(trials["translated"][..., 0], previous[..., 1])
    assert torch.equal(trials["offset"], (original + 3./255.).clamp_max(1))
    with pytest.raises(ValueError):
        integrity.reencode(native.resize((32, 32)), 85)


def test_invalid_clock_and_nonfinite_history_use_original():
    now, past = pair()
    for bad in (None, 0, past.captured.replace(tzinfo=timezone.utc)):
        assert guarded.eligibility(now, replace(past, captured=bad), "a") == ("incompatible_clock", 0.)
    head = e7.ResidualHead(True).eval()
    with torch.no_grad():
        head.layers[-1].bias.fill_(float("nan"))
    model = torch.nn.Identity().eval()
    pairs = [(now, past, "a"), (now, None, None)]
    res = guarded.classify_batch(model, head, pairs)
    assert [reason for _, reason in res] == ["invalid_temporal_scores", "missing"]
    assert torch.equal(res[0][0], res[1][0])
    for invalid in ([], pairs*9):
        with pytest.raises(ValueError):
            guarded.classify_batch(model, head, invalid)
