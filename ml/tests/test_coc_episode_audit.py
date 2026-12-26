"""The episode audit must preserve labels, identities and sampling boundaries."""
import hashlib
import json

import numpy as np
import pytest

from ml.eval import coc_episode_audit as audit
from ml.eval import coc_episode_replay as replay


def test_row_major_votes_distinguish_common_errors_from_disagreements():
    mask = np.array([[255, 2, 0, 2], [1, 2, 255, 2]], dtype=np.uint8)
    votes = np.full((12, 4), 2, dtype=np.uint8)
    votes[:, 0] = 0
    votes[:, 1] = 1
    votes[:11, 2] = 0
    positive, missed = audit.vote_maps(mask, votes)
    np.testing.assert_array_equal(positive, mask == 2)
    np.testing.assert_array_equal(missed, [[False, True, False, True], [False] * 4])
    with pytest.raises(ValueError, match="grid"):
        audit.vote_maps(mask, votes[:-1])


@pytest.mark.parametrize("role", ["calibration", "test", "train", "other"])
def test_replay_never_selects_other_roles(tmp_path, role):
    with pytest.raises(ValueError, match="fit or validation"):
        replay.roster(tmp_path, role)


def test_vote_archive_binds_order_roster_label_counts_and_checkpoints(tmp_path, monkeypatch):
    path = tmp_path / "votes.npz"
    hashes = {k: str(i) for i, k in enumerate(replay.TRIALS)}
    rows = [{"sample_id": s, "pixel_counts": {"2": n}} for s, n in zip("abc", [2, 0, 1])]
    meta = dict(role="fit", split=replay.e5.SPLIT_SHA, receipts=replay.RECEIPTS, trials=hashes,
                samples=list("abc"), counts=[2, 0, 1], classes=replay.CLASS_NAMES, replay_sha256="sha")
    values = np.zeros((12, 3), dtype=np.uint8)
    monkeypatch.setitem(audit.PREDICTIONS, "fit", hashlib.sha256(values.tobytes()).hexdigest())
    np.savez(path, metadata=json.dumps(meta), votes=values)
    votes, source = audit.read_votes(path, "fit", rows, hashes)
    assert source == "sha" and [v.shape for v in votes] == [(12, 2), (12, 0), (12, 1)]
    for changes in (dict(role="test"), dict(counts=[1, 0, 2]), dict(trials=dict(reversed(hashes.items()))),
                    dict(samples=list("cba")), dict(trials={**hashes, "cosine-17": "changed"})):
        np.savez(path, metadata=json.dumps(meta | changes), votes=values)
        with pytest.raises(ValueError, match="identity"):
            audit.read_votes(path, "fit", rows, hashes)
    values[0, 0] = 1
    np.savez(path, metadata=json.dumps(meta), votes=values)
    with pytest.raises(ValueError, match="training-host"):
        audit.read_votes(path, "fit", rows, hashes)
    values[0, 0] = 255
    np.savez(path, metadata=json.dumps(meta), votes=values)
    with pytest.raises(ValueError, match="values"):
        audit.read_votes(path, "fit", rows, hashes)


def test_log_join_uses_source_time_across_midnight_and_excludes_publisher_end():
    event = {"start": "2024-07-13-22-02-06", "end": "2024-07-14-09-21-34", "reason": "cover"}
    for sample in (event["start"], "2024-07-14-00-17-51", "2024-07-14-09-21-33"):
        assert audit.events_at(sample, [event]) == ["cover"]
    assert audit.events_at(event["end"], [event]) == []
    next_event = {"start": event["end"], "end": "2024-07-14-10-01-00", "reason": "stronglight"}
    assert audit.events_at(event["end"], [event, next_event]) == ["stronglight"]
    assert audit.events_at("2024-07-14-09-21-35", [event]) == []


def test_nearest_reference_excludes_own_episode_and_counts_distinct_dates():
    features = np.array([0., .01, 1., 1.01, 1.02, 2., 3., 5.])[:, None]
    groups = np.array([1, 1, 2, 2, 2, 3, 4, 5])
    nearest, distance = audit.distinct_neighbors(features, groups, np.array([0, 6]), np.arange(7))
    # Three other dates are required, regardless of how many tiles they have.
    np.testing.assert_array_equal(nearest, [2, 5])
    np.testing.assert_allclose(distance, [3., 2.99])
    with pytest.raises(ValueError, match="other-episode"):
        audit.distinct_neighbors(features, groups, np.array([0]), np.arange(6))


def test_tile_features_ignore_annotation_availability_and_model_predictions():
    mask = np.full((512, 512), 255, dtype=np.uint8)
    mask[30:33, 31:33] = 2
    mask[64, 64] = 0
    rgb = np.zeros((512, 512, 3), dtype=np.uint8)
    rgb[0:32, 0:32, 0] = 128
    features, counts, missed = audit.describe_tiles(rgb, mask, mask == 2)
    other = audit.describe_tiles(rgb, np.zeros_like(mask), np.zeros_like(mask, dtype=bool))
    np.testing.assert_array_equal(features, other[0])
    np.testing.assert_array_equal(counts.sum(0), [1, 0, 6])
    np.testing.assert_array_equal(missed[[0, 1, 16, 17]], [2, 2, 1, 1])
    assert features[0, 0] == 128 and features[1, 0] == 0
    with pytest.raises(ValueError, match="native"):
        audit.tiles(mask[1:])
