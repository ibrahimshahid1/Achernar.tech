"""Transfer invariants. No raw observations or trained weights required."""
from __future__ import annotations

import io
import json
from datetime import datetime, timedelta, timezone

import numpy as np
from PIL import Image
import pytest

torch = pytest.importorskip("torch")

from ml.eval import coc_external as ext, coc_kho_score as score, coc_sky_report as sky
from ml.eval import coc_trex_cadence as cadence, coc_trex_replay as replay, coc_trex_votes as votes


def test_central_crop_does_not_stretch_or_scale_light():
    raw = np.zeros((480, 553, 3), np.uint8)
    raw[:, 36:516] = [178, 40, 2]
    encoded = io.BytesIO()
    Image.fromarray(raw).save(encoded, format="PNG")
    x = ext.decode(encoded.getvalue(), (553, 480), "PNG")
    assert x.shape == (3, 128, 128)
    assert x.dtype == torch.float32 and x.is_contiguous()
    assert torch.equal(x, torch.tensor([178, 40, 2])[:, None, None].expand_as(x)/255)
    with pytest.raises(ValueError):
        ext.decode(encoded.getvalue(), (480, 553), "PNG")


def test_counts_match_frozen_grid_and_obstruction_owner():
    g = torch.Generator().manual_seed(123)
    logits = torch.randn(3, 128, 128, generator=g)
    logits[:, 60:65, 60:65] = 0
    next_head = torch.randn(3, 128, 128, generator=g)
    next_head[2] = 50
    counts = ext.counts(logits, current=next_head)
    for name, area in ext.APERTURES.items():
        actual = counts[name]
        expected = sky.measure(logits, next_head, torch.from_numpy(area))
        assert actual["support"] == expected["support"]
        assert actual["visible"] == expected["visible"]
        assert actual["cloud"] == {"original": expected["current_cloud"], "current": expected["cloud"]}
    with pytest.raises(ValueError):
        ext.counts(logits, current=torch.full_like(logits, float("nan")))


def test_ensemble_is_median_of_fractions_and_missing_is_retained():
    views = {s: dict(support=100, visible=n, cloud={"original": k})
             for s, n, k in ((17, 10, 1), (18, 100, 80), (19, 12, 6))}
    assert ext.ensemble(views)["original"] == 0.5
    views[18].update(visible=0, cloud={"original": 0})
    assert ext.ensemble(views)["original"] is None
    del views[18]
    with pytest.raises(ValueError):
        ext.ensemble(views)


def test_complete_cohort_and_digest_before_external_inference(tmp_path):
    (tmp_path / "kho_index.csv").write_text("wrong")
    with pytest.raises(ValueError):
        score.kho.roster(tmp_path)
    (tmp_path / "archive.tar").write_bytes(b"")
    with pytest.raises(ValueError):
        list(score.kho.frames(tmp_path / "archive.tar", {}))


def test_unpaired_rows_or_counts_raise():
    view = ext.counts(torch.zeros(3, 128, 128), current=torch.zeros(3, 128, 128))
    rec = {"a": {"class_in_tar": "ClearNoAurora"}}
    a = json.dumps({"id": "a", "apertures": view})
    b = json.dumps({"id": "b", "apertures": view})
    streams = {i: [a] for i in ext.TRIALS}
    assert len(list(score.combine(streams, rec))) == 3
    for bad in ([a, a], [b], []):
        with pytest.raises(ValueError):
            list(score.combine({**streams, 19: bad}, rec))
    view["48"]["visible"] = 99999
    with pytest.raises(ValueError):
        list(score.combine({**streams, 19: [json.dumps({"id": "a", "apertures": view})]}, rec))


def test_immediate_and_downsampled_schedules_are_separate():
    def row(seconds, name, prior, sequence, index=0):
        stamp = datetime(2024, 1, 1, 6, tzinfo=timezone.utc) + timedelta(seconds=seconds)
        return dict(camera="gill", id=name, utc=stamp.isoformat(), source_index=index,
                    previous_id=prior, sequence=sequence)
    data = [row(0, "a", None, "a"), row(3, "b", "a", "a", 1),
            row(180, "c", None, "c"), row(1200, "d", None, "d")]
    schedules = replay.schedule(data)
    assert schedules["immediate"] == {"a": None, "b": "a", "c": None, "d": None}
    assert schedules["lag1200_probe"] == {"d": "a"}
    for change in (dict(previous_id="c"), dict(sequence="c")):
        with pytest.raises(ValueError):
            replay.schedule(data[:-1] + [{**data[-1], **change}])
    with pytest.raises(ValueError):
        replay.schedule([data[0], {**data[1], "camera": "other"}])
    # An interior missing frame changes packed offsets, never acquisition slots.
    packed = [data[0], row(6, "x", None, "x", 1), data[-1],
              row(1203, "y", "d", "d", 1), row(1206, "z", "y", "d", 2)]
    assert replay.schedule(packed)["lag1200_probe"] == {"d": "a", "z": "x"}


def test_residual_reproduces_level_screen():
    rgb = torch.full((3, 128, 128), .5)
    assert cadence.residual(rgb, rgb) == 0
    assert cadence.residual(rgb, rgb + 3/255) == 0
    changed = rgb.clone()
    changed[:, :, :20] -= 3/255
    assert cadence.residual(rgb, changed) == pytest.approx(3, abs=1e-4)


def test_consensus_retains_uncertainty_and_vetoes_repeat_conflicts():
    assert votes.proposal("?", "?", "B", "B") == "B"
    assert votes.proposal("S", "C", "V", "V") == "?"
    assert votes.proposal("S", "S", "V", "?") == "?"
    assert votes.proposal("C", "C", "B", "B") == "?"
    row = dict(zip(votes.READERS, ("S"*9, "S"*9, "V"*9, "V"*9), strict=True))
    assert votes.votes(row) == "S"*9
    assert votes.votes(row, {**row, "sky-b": "C"+"S"*8}) == "?"+"S"*8
    with pytest.raises(ValueError):
        votes.unique([("04", "a"), ("04", "b")])
    with pytest.raises(ValueError):
        votes.decode({}, {})
