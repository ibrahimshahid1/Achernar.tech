"""Coverage on the active producer grid with partially annotated native pixels."""

import pytest
import torch

from ml.eval.coc_area_heads import camera_area, variants
from ml.train.coc_temporal import MAX_AGE


def test_boundary_excludes_padding_and_counts_native_subpixels():
    keep = torch.zeros((8, 24), dtype=torch.bool)
    keep[0, :] = True
    keep[:4, 0] = True
    keep[5:, 12:16] = True
    mask = torch.ones((2, 6), dtype=torch.bool)
    mask[:, 5] = False
    z = torch.zeros((3, 2, 6))
    z[2, 0, :3] = 1
    z[2, :, 5] = 2
    a = camera_area(z, mask, keep)
    assert a["blocked"] == 3 and a["support"] == 10 and not a["declines"]
    assert a["labelled"] == 35 and a["labelled_blocked"] == 15
    z[2, 1, 3] = 1
    assert camera_area(z, mask, keep)["declines"]
    active = mask.repeat_interleave(4, 0).repeat_interleave(4, 1)
    native = z.argmax(0).repeat_interleave(4, 0).repeat_interleave(4, 1)
    assert camera_area(z, mask, keep)["labelled_blocked"] == int((active & keep & (native == 2)).sum())


def test_invalid_camera_or_native_grid_stops_evaluation():
    mask = torch.ones((2, 3), dtype=torch.bool)
    observed = mask.repeat_interleave(4, 0).repeat_interleave(4, 1)
    z = torch.zeros((3, 2, 3))
    for bad, active, known in [
        (z, ~mask, observed),
        (z[0], mask, observed),
        (z, mask, mask),
        (z, mask.float(), observed),
        (z * float("nan"), mask, observed),
    ]:
        with pytest.raises(ValueError):
            camera_area(bad, active, known)


def test_no_correction_without_usable_history():
    z = torch.zeros((2, 3, 1, 1))
    z[:, 2] = 1.0
    scores = {"original": z, "weighted_temporal": z.clone()}
    offset = torch.tensor([0.0, 0.0, 1.1])
    for age in (0, -1, MAX_AGE + 1):
        assert torch.equal(variants(scores, 0, age, offset)["remove_temporal"], z[0])
    for age in (1, MAX_AGE):
        assert int(variants(scores, 1, age, offset)["remove_temporal"].argmax(0)) == 0
    scores["weighted_temporal"][0, 1] = 1
    with pytest.raises(ValueError, match="Inactive"):
        variants(scores, 0, 0, offset)
