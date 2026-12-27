"""Episode ownership, measurement support and paired transfer comparisons."""

import numpy as np
import pytest

from ml.eval import coc_era_transfer as transfer
from ml.train import coc_era as era


def fixture():
    rows = []
    plan = {}
    for period, n in zip(era.ERAS, (10, 5), strict=True):
        for i in range(n):
            group = f"{period}-{i}"
            plan[group] = i % 5
            for j in range(2):
                rows.append(
                    dict(
                        split="train",
                        training_eligible=True,
                        sample_id=f"{group}-{j}",
                        split_group=group,
                        camera_era=period,
                        pixel_counts={"0": 8, "1": 6, "2": 1},
                    )
                )
    return rows, plan


def test_era_matching_preserves_complete_episodes_and_same_test():
    rows, plan = fixture()
    for i in range(5):
        a, b = [era.partition(rows, plan, i, key) for key in era.ERAS]
        assert a["evaluation"] == b["evaluation"] and len(a["evaluation"]) == 6
        assert len(a["fit"]) == len(b["fit"]) == 8
        for branch in (a, b):
            assert set(branch["fit"]).isdisjoint(a["evaluation"])
            assert {r["sample_id"] for r in rows if r["split_group"] in branch["groups"]} == set(branch["fit"])
            assert all(plan[k] != i and k.startswith(branch["era"]) for k in branch["groups"])
            reordered = [dict(r, pixel_counts=None) for r in rows[::-1]]
            assert era.partition(reordered, plan, i, branch["era"])["groups"] == branch["groups"]
    with pytest.raises(ValueError, match="exact"):
        era.subset({"a": 6, "b": 3}, 4, 1)
    assert era.subset({"a": 6, "b": 3, "c": 2}, 5, 1) == {"b", "c"}


@pytest.mark.parametrize(
    "change",
    [
        {"split": "test"},
        {"training_eligible": False},
        {"camera_era": "other"},
        {"camera_era": era.ERAS[1]},
        {"split_group": "unexpected"},
    ],
)
def test_invalid_era_episode(change):
    rows, plan = fixture()
    rows[0].update(change)
    with pytest.raises(ValueError):
        era.partition(rows, plan, 1, era.ERAS[1])


def test_age_and_native_pixel_support():
    r = fixture()[0][0]
    base = [7, 0, 1, 0, 6, 0, 0, 0, 1]
    item = dict(
        name=r["sample_id"],
        group=r["split_group"],
        era=r["camera_era"],
        age=58,
        change=0.25,
        counts={k: base for k in transfer.ARMS},
    )
    assert transfer.verify_frame(item, r, {"seconds": 58}).shape == (len(transfer.ARMS), 9)
    with pytest.raises(ValueError, match="observation"):
        transfer.verify_frame(item, r, None)
    item["counts"][transfer.CURRENT] = [8, 0, 0, 0, 6, 0, 0, 0, 1]
    with pytest.raises(ValueError, match="column"):
        transfer.verify_frame(item, r, {"seconds": 58})
    bad = {k: [8, 0, 0, 0, 5, 0, 0, 0, 1] for k in transfer.ARMS}
    with pytest.raises(ValueError, match="native"):
        transfer.verify_frame(dict(item, counts=bad), r, {"seconds": 58})


def test_source_order_and_difference_of_gains():
    rows, _ = fixture()
    data = np.tile([8, 0, 0, 3, 3, 0, 0, 0, 1], (3, 2, len(rows), len(transfer.ARMS), 1))
    t = transfer.ARMS.index(transfer.TEMPORAL)
    # The earlier model gains 1/2 cloud IoU on every image.
    data[:, 0, :, t] = [8, 0, 0, 0, 6, 0, 0, 0, 1]
    for i, key in enumerate(era.ERAS):
        out = transfer.by_target(rows, data, key, draws=64)
        assert out["results"]["transfer"]["passes"] == bool(i)
        assert out["results"]["within"]["passes"] != bool(i)
        expected = i - 0.5
        d = out["contrasts"]["interaction"]["cloud_iou"]
        assert d["by_seed"] == [expected] * 3 and d["paired_95"] == [expected, expected]
        assert out["episodes"] == (10 if i == 0 else 5)
        assert out["pixels"] == [v * out["images"] for v in (8, 6, 1)]


def test_seed_and_recall_gates_are_required():
    result = dict(
        cloud_iou=dict(by_seed=[0.1, 0.2, -0.01], paired_95=[0.04, 0.25]), cloud_recall=dict(delta=0.05)
    )
    assert not transfer.passes(result)
    result["cloud_iou"]["by_seed"][-1] = 0.01
    assert transfer.passes(result)
    result["cloud_recall"]["delta"] = -0.01
    assert not transfer.passes(result)
