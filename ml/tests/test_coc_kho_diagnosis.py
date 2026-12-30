"""Synthetic invariants for frozen residual diagnosis. No external files required."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ml.eval import coc_kho_appearance as appearance, coc_kho_diagnosis as diag
from ml.eval import coc_kho_inputs as cache, coc_kho_intervention as probe
from ml.train import coc_residual as residual, coc_temporal as temporal


def controls():
    return {key: residual.Head(key.rsplit("_", 1)[-1]).eval() for key in probe.HEADS}


def test_fixed_mask_strict_ties_and_skip_logits():
    x = torch.zeros(5, 21)
    # Clear and cloud win ties against obstruction. Tied sky logits mean clear.
    x[:, :3] = torch.tensor([[4, 4, 4], [3, 4, 4], [0, 1, 2], [3, 2, 3], [0, -10, -5]])
    heads = controls()
    with torch.no_grad():
        heads[diag.CURRENT].layers[-1].bias.copy_(torch.tensor([0, 2, 20]))
    n, values = probe.evaluate(x, heads)
    assert n == 4 and values.keys() == set(probe.ARMS)
    assert values["original"] == values["equal_current"] == 1
    assert values[diag.CURRENT] == values["neutral_logits"] == 3
    with pytest.raises(ValueError):
        probe.evaluate(x[2:3], heads)
    x[0, 5] = float("nan")
    with pytest.raises(ValueError):
        probe.evaluate(x, heads)


def test_rgb_split_uses_unnormalized_luma_and_preserves_skipped_channels():
    h = controls()[diag.CURRENT]
    h.mean.copy_(torch.linspace(.05, .4, 21))
    h.scale.copy_(torch.linspace(.01, .3, 21))
    x = torch.linspace(.05, .95, 3*21).reshape(3, 21)
    z = h.normalize(x)
    changes = dict(probe.neutralize(h, x))
    assert len(changes) == len(probe.ARMS)-len(probe.HEADS)-1
    for k, v in changes.items():
        assert not v[:, 9:].any()
        if k != "neutral_logits":
            assert torch.equal(z[:, :3], v[:, :3])
    light = changes["neutral_chroma"][:, 3:6] * h.scale[3:6]
    color = changes["neutral_luminance"][:, 3:6] * h.scale[3:6]
    assert torch.allclose(light, light[:, :1])
    assert torch.allclose(color @ x.new_tensor(probe.LUMA), torch.zeros(3), atol=1e-7)
    assert torch.allclose(light+color+h.mean[3:6], x[:, 3:6])
    assert not changes["neutral_luminance"][:, 8].any()
    assert torch.equal(changes["neutral_chroma"][:, 8], z[:, 8])
    assert not changes["neutral_chroma_spatial"][:, 6:8].any()
    assert not changes["neutral_appearance"][:, 3:].any()


def test_cache_matches_frozen_xy_features_and_history_drops_out():
    rng = torch.Generator().manual_seed(124)
    now, previous, logits, history = torch.rand(4, 1, 3, 128, 128, generator=rng)
    features = temporal.features(now, logits, previous, history, torch.tensor([1199.]))
    gray, detail, texture = temporal._appearance(now)
    rgb = torch.cat([now, detail, texture, temporal._mean(gray, 9)], dim=1)
    x = probe.assembled(logits[0, :, cache.MASK].T.numpy(), rgb[0, :, cache.MASK].T.numpy())
    assert tuple(x.shape) == (7232, 21)
    torch.testing.assert_close(features[0, :9, cache.MASK].T, x[:, :9], rtol=0, atol=0)
    h = controls()[diag.CURRENT]
    with torch.no_grad():
        h.layers[-1].weight.fill_(.1)
    assert torch.equal(h(x), h(features[0, :, cache.MASK].T))
    y = x.clone()
    y[:, 9:] = 100.
    heads = controls()
    heads[diag.CURRENT] = h
    assert probe.evaluate(x, heads) == probe.evaluate(y, heads)


def test_decomposition_shares_interaction_and_reconstructs_each_image():
    # Joint brightness and color term with no spatial effect.
    values = {k: np.array([.2, .6]) for k in probe.ARMS}
    values["original"] = np.array([0., .75])
    values[diag.CURRENT] = values["neutral_spatial"] = np.array([.8, .4])
    result = diag.decompose(values)
    for k in ("luminance", "chroma"):
        np.testing.assert_allclose(result[k], [.3, -.1])
    np.testing.assert_allclose(result["spatial"], 0.)
    np.testing.assert_allclose(result["scores_and_bias"], [.2, -.15])


def test_groups_are_defined_before_probing_other_heads():
    cloudy = np.array([False, False, False, True, True])
    scores = dict(original=np.array([.5, .7, .4, .4, .7]),
                  weighted_current=np.array([.6, .7, .1, .6, .1]),
                  equal_current=np.array([.5, .7, .6, .5, .6]))
    result = diag.compare(scores, cloudy)
    assert result["new_false_positives"] == 1
    new = result["methods"]["equal_current"]
    assert new["corrected_new_false_positives"] == new["additional_false_positives_vs_current"] == 1
    assert new["cloudy_recovered_vs_current"] == new["additional_misses_vs_current"] == 1
    assert new["confusion"] == dict(tn=1, tp=1, fn=1, fp=2)
    assert diag.groups(scores, cloudy)["cloudy_new_miss"].tolist() == [False]*4 + [True]


def test_pairing_rejects_duplicates_missing_arms_and_drift(tmp_path):
    path = tmp_path / "probe.jsonl"
    ref = {k: dict(visible=2, cloud=dict(original=1, current=1)) for k in ("a", "b")}
    row = dict(id="a", cloud=dict.fromkeys(probe.ARMS, 1), n=2)
    second = dict(row, id="b", cloud=dict(row["cloud"], equal_current=2))

    def join(*rows):
        path.write_text("".join(json.dumps(r)+"\n" for r in rows))
        return diag.join(path, ["a", "b"], ref)

    assert diag.by_arm(join(second, row))["equal_current"].tolist() == [.5, 1.]
    for bad in ([], [row], [row, row, second], [row, dict(second, n=1)],
                [row, dict(second, cloud={})], [row, dict(second, n=True)],
                [row, dict(second, cloud=dict(second["cloud"], original=2))]):
        with pytest.raises(ValueError):
            join(*bad)


def test_profile_counts_images_and_rejects_swapped_names(tmp_path):
    x = np.array([[.1, .2, .3, 0, .2, .3], [.5, .2, .1, 0, .1, .3]], dtype=np.float32)
    np.save(tmp_path / "appearance.npy", np.broadcast_to(x[:, None], (2, cache.PIXELS, 6)))
    (tmp_path / "roster.json").write_text('["b","a"]')
    values = appearance.khonet(tmp_path, ["a", "b"])
    assert values[0, 7] == pytest.approx(.4)
    assert values[1, 8] == pytest.approx(0., abs=1e-6)
    result = appearance.profile(values, values[:1])
    assert result["count"] == 2
    assert result["features"]["red_minus_blue"]["below_fit_q05"] == 1
    with pytest.raises(ValueError):
        appearance.khonet(tmp_path, ["b", "c"])


def test_nonfinite_head_is_never_a_clear_vote():
    heads = controls()
    with torch.no_grad():
        heads["cross_equal_current"].layers[-1].bias[1] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        probe.evaluate(torch.zeros(4, 21), heads)


def test_shared_appearance_receipt_is_bound_to_each_seed(tmp_path):
    for key in ("17", "18", "19"):
        folder = tmp_path / key
        folder.mkdir()
        (folder / "receipt.json").write_text(key)
    old = probe.input_receipts(tmp_path, 18)
    assert old.keys() == {"17", "18"}
    assert probe.input_receipts(tmp_path, 17).keys() == {"17"}
    (tmp_path / "19" / "receipt.json").write_text("different")
    assert old == probe.input_receipts(tmp_path, 18)
    (tmp_path / "17" / "receipt.json").write_text("different")
    assert old != probe.input_receipts(tmp_path, 18)


def test_fit_ranges_preserve_ties_and_score_bins():
    values = np.repeat(np.arange(6.)[:, None], 9, axis=1)
    scores = dict(original=np.array([0, .1, .5, .51, .6, 1.]),
                  weighted_current=np.array([.9, .1, .7, .5, .2, .6]))
    dates = np.array(["a"]*3+["b"]*3)
    ranges = diag.by_fit_range(scores, dates == "b", dates, values, values[1:-1])["luma"]["ranges"]
    assert ranges["below"]["all"]["new_overcall"] == 1
    assert ranges["middle"]["all"]["new_overcall"] == ranges["middle"]["all"]["new_miss"] == 1
    assert ranges["above"]["all"]["new_miss"] == 1
    for row in ranges.values():
        for key in ("original_true_negative", "new_overcall"):
            assert row["all"][key] == sum(r[key] for r in row["by_original_fraction"])
