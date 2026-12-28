import pytest

from ml.eval.bge import reserve_tolerance as study


def row(field="compact_gaussian"):
    return dict(seed=study.validation.SEEDS[0], field=field, offset=300)


def test_failed_landing_never_becomes_a_rendered_visit(monkeypatch):
    def unavailable(*_):
        pytest.fail("A failed visit cannot be retroactively rendered as a landing")

    monkeypatch.setattr(study, "render_pair", unavailable)
    assert all(item is None for item in study.grade(row(), dict(target=None, optical=None)).values())


def test_zero_must_reproduce_the_original_exposure():
    visit = row()
    record = dict(target=9977, elapsed_ms=67800)
    scene = study.scene_for(visit["seed"], visit["field"])
    original = study.validation.optical_pair(scene, record["elapsed_ms"], record["target"])
    samples = study.grade(visit, dict(record, optical=original))
    assert samples["0"] == original
    assert samples["-1"]["midpoint_ms"] == samples["+1"]["midpoint_ms"] == original["midpoint_ms"]
    assert samples["-1"]["mid_error"] == original["mid_error"] - 1
    assert samples["+1"]["mid_error"] == original["mid_error"] + 1
    with pytest.raises(ValueError, match="Zero-residual"):
        study.grade(visit, dict(record, optical=dict(original, area_percent=42)))


def test_envelope_requires_the_same_visit_to_pass_both_signs():
    def visit(failed):
        samples = {study.offset_key(r): dict(area_percent=6 if r == failed else 4, mid_error=0)
                   for r in study.RESIDUALS}
        return dict(arms={arm: dict(samples=samples) for arm in study.ARMS})

    report = study.summarize_group([visit(-1), visit(1)])
    for arm in study.ARMS:
        result = report["arms"][arm]
        assert result["signed"]["-1"]["passes"] == result["signed"]["+1"]["passes"] == 1
        assert result["all_samples_through"]["0"] == 2
        assert result["all_samples_through"]["1"] == 0
    assert report["paired_all_samples_through"]["1"] == dict(both=0, gained=0, lost=0)


def test_envelope_includes_inner_samples_when_the_outer_samples_pass():
    samples = {study.offset_key(r): dict(area_percent=6 if r == 2 else 4) for r in study.RESIDUALS}
    assert study.robust(samples, 1)
    assert not study.robust(samples, 5)
    assert study.passes(samples["+5"])
