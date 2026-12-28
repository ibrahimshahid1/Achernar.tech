from ml.eval.bge import glow_catalog_residual as residual


def accepted(distances, maxima):
    return {
        "reason": "catalog_position_corroborated",
        "distances_px": distances,
        "registration": [{"max_holdout_error_px": error} for error in maxima],
    }


def test_uses_only_observed_epochs_for_masked_target_residual():
    data = accepted([0.6], [0.50, 0.10])
    result = residual.residual_check(data)
    assert result["limits_px"] == [0.50]
    assert result["reason"] == "target_residual_exceeds_limit"


def test_verified_holdout_error_scales_each_observed_epoch_separately():
    data = accepted([0.35, 0.75], [0.1, 0.4])
    result = residual.residual_check(data)
    assert result["limits_px"] == [0.5, 0.8]
    assert result["accepted"]
    data["distances_px"] = [0.65, 0.75]
    assert not residual.residual_check(data)["accepted"]


def test_initial_catalog_abstention_cannot_be_reversed():
    data = {"reason": "ambiguous_compact_match"}
    result = residual.residual_check(data)
    assert not result["accepted"] and result["reason"] == data["reason"]
