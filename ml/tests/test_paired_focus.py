"""Paired width comparisons receive no unseen exposures or truth positions."""
import pytest

from ml.eval.bge import paired_focus as study, traditional_focus as classic
from ml.eval.bge import recovery_sweeps as series


def receipt(best):
    positions = classic.grid(10000, 17, 50)
    path = classic.route([10000], [*positions, 10000 if best is None else best])
    return dict(best_position=best, path=path, travel=classic.travel(path),
                frame_ids=list(range(51)), frame_count=51, positions=positions)


@pytest.mark.parametrize("a,b,decision,choice", [
    (None, None, None, "neither"), (None, 9920, 9920, "registered"),
    (10040, None, 10040, "original"), (10012, 10037, 10025, "midpoint"),
    (10012, 10038, None, "disagreement"), (9734, 9738, 9736, "midpoint"),
])
def test_two_fits_charge_one_scan_and_one_landing(a, b, decision, choice):
    out = study.matched_grid(receipt(a), receipt(b))
    assert out["best_position"] == decision and out["choice"] == choice
    assert out["path"][-1] == (10000 if decision is None else decision)
    assert out["frame_count"] == len(set(out["frame_ids"])) == 51
    assert out["travel"] == 1200+abs(out["path"][-1]-10400)
    assert max(abs(x-y) for x, y in zip(out["path"], out["path"][1:])) <= 500


def test_refuses_another_scan_and_changed_grid():
    a, b = receipt(10000), receipt(10000)
    b["frame_ids"].reverse()
    with pytest.raises(ValueError, match="acquisition"):
        study.matched_grid(a, b)
    b = receipt(10000)
    b["positions"][0] += 1
    with pytest.raises(ValueError, match="17-position"):
        study.matched_grid(a, b)


def test_grid_translation_and_stress_renderers_are_paired():
    assert len({offset % 50 for offset in series.PHASES.values()}) == 7
    for seed, shift in series.PHASES.items():
        assert series.starts(seed) == tuple(x+shift for x in study.scenes.START_OFFSETS)
    field = study.scenes.FAMILIES["compact_gaussian"]
    seed = next(iter(series.PHASES))
    args = (field, seed, "coarse", 10050, 2)
    legacy = study.scenes.render_frame(*args).input_hashes()
    assert series.renderer("phase")(*args).input_hashes() == legacy
    for name in ("pointed", "flat", "variable"):
        assert series.COHORTS[name] == series.COHORTS["phase"]
        renderer = series.renderer(name)
        assert legacy != renderer(*args).input_hashes() == renderer(*args).input_hashes()
        with pytest.raises(ValueError, match="fresh"):
            series.run(None, None, name, raw_cache="unexpected")
    focus = 10000+field.offset
    width = study.profiles.profile_parameters
    for p in (1.4, 2., 3.2):
        left, best, right = [width(field, x, 1., 0., response_power=p)["sigma_px"]
                             for x in (focus-50, focus, focus+50)]
        assert best < left == right
    with pytest.raises(ValueError):
        width(field, focus, 1., 0., response_power=float("nan"))


def test_slope_probe_crosses_phase_with_seed_and_preserves_the_minimum():
    field = study.scenes.FAMILIES["compact_gaussian"]
    focus = 10000+field.offset
    for seed in series.CROSSED:
        assert len(set(series.starts(seed))) == 21
        assert set(series.starts(seed)) == {d+p for p in (-17, 0, 17)
                                           for d in study.scenes.START_OFFSETS}
    seed = series.CROSSED[0]

    def draws(source, p):
        return {series.renderer(k)(source, seed, "coarse", p, 1).input_hashes()["image"]
                for k in ("balanced", "left", "right")}

    assert len(draws(field, focus)) == 1
    assert len(draws(field, focus-100)) == len(draws(field, focus+100)) == 3
    assert len(draws(study.scenes.FAMILIES["starless_masked_crossing"], focus+100)) == 1


def test_mixed_probe_preserves_station_conditions_and_shifted_starts():
    assert set(series.MIXED_PHASES).isdisjoint(series.PHASES)
    assert sorted(series.MIXED_PHASES.values()) == sorted(series.PHASES.values())
    for seed, shift in series.MIXED_PHASES.items():
        assert series.starts(seed) == tuple(x+shift for x in study.scenes.START_OFFSETS)
    field = study.scenes.FAMILIES["compact_gaussian"]
    focus = 10000+field.offset
    for position in (focus-100, focus, focus+100):
        args = (field, seed, "coarse", position, 0)
        draws = [series.renderer(k)(*args).image.tobytes() for k in series.MIXED]
        assert len(set(draws)) == (1 if position == focus else 3)
        assert draws[0] == series.renderer("variable")(*args).image.tobytes()
        assert draws[0] != series.renderer("balanced")(*args).image.tobytes()


def test_drawn_optics_keep_one_response_per_field_and_seed():
    roster = series.rendering("drawn")["optics"]
    old = set(series.MIXED_PHASES) | set(series.PHASES) | set(series.CROSSED)
    assert set(series.DRAWN_PHASES).isdisjoint(old)
    for seed, shift in series.DRAWN_PHASES.items():
        assert series.starts(seed) == tuple(x+shift for x in study.scenes.START_OFFSETS)
        for name, field in study.scenes.FAMILIES.items():
            params = series.drawn_optics(field, seed)
            assert params == roster[str(seed)][name]
            assert -.15 <= params["skew"] <= .15
            assert 1.4 <= params["response_power"] <= 3.2
    inputs = (study.scenes.FAMILIES["moffat_weak"], seed, "coarse", 9900, 1)
    render = series.renderer("drawn")
    assert render(*inputs).input_hashes() == render(*inputs).input_hashes()
    assert render(*inputs).input_hashes() != series.renderer("variable")(*inputs).input_hashes()
