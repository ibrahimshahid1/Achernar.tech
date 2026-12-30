"""Checks for exact age invariance and causal routing in the external replay."""
import pytest
import torch

from ml.eval import coc_trex_noage as probe
from ml.train import coc_temporal as temporal


def test_age_check_tests_full_logits_and_preserves_input():
    features = torch.zeros(4, 3, temporal.CHANNELS)
    features[..., -1] = 336.25 / temporal.MAX_AGE
    start = features.clone()
    result, checks = probe.age_check(lambda f: f[..., :3], features, 336.25, 1200.25)
    assert result.shape == (3, 4, 3)
    assert checks == len(probe.AGE_PROBES) + 1
    assert torch.equal(start, features)

    def age_leak(values):
        logits = values[..., :3].clone()
        # The first two logits still have identical class decisions.
        logits[..., 2] = values[..., -1]
        return logits

    with pytest.raises(ValueError, match="changed logits"):
        probe.age_check(age_leak, features, 336.25, 1200.25)


def test_gate_uses_real_age_and_pair_status_even_when_head_ignores_clock():
    support = [(336, "fit-a"), (335, "fit-b"), (335, "fit-b")]
    allowed = dict(previous_id="prior", content="paired", age=336.1)
    assert probe.availability(allowed, 336, support)[3] == dict(
        fit_episodes=2, frozen_content_and_age_route="paired", diagnostic_route="retrospective_probe_only")
    adjacent = dict(allowed, age=3.1)
    assert probe.availability(adjacent, 3, support)[3]["diagnostic_route"] == "underrepresented_age"
    blocked = dict(adjacent, content="near_duplicate")
    assert probe.availability(blocked, 3, support)[3]["diagnostic_route"] == "near_duplicate"
    missing = dict(previous_id=None, content="missing", age=None)
    assert probe.availability(missing, 3, support)[3]["diagnostic_route"] == "missing_contiguous_slot"


def test_archived_seed_count_check_covers_original_current_and_temporal():
    old = dict(support=12, visible=10, cloud=dict(original=4, current=5, temporal=6))
    live = dict(old, cloud=dict(old["cloud"], noage=3))
    assert probe.check_frozen_counts(live, old)
    for arm in old["cloud"]:
        changed = dict(live, cloud=dict(live["cloud"], **{arm: live["cloud"][arm]+1}))
        assert not probe.check_frozen_counts(changed, old)
