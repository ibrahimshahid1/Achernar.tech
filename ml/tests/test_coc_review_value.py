import pytest

from ml.eval import coc_review_value as value


def test_only_error_difference_can_skip_equal_predictions():
    rows = [dict(name="a", counts=[0, 0, 0], support=100, admit=["keep"], camera=[1, 1, 2]),
            dict(name="b", counts=[100, 0, 0], support=100, admit=["keep"], camera=[1, 0, 2]),
            dict(name="b", counts=[100, 0, 0], support=100, admit=["keep"], camera=[1, 1, 2]),
            dict(name="c", counts=[0, 0, 0], support=100, admit=["decline"], camera=None)]
    ref = dict(certain_good=1, certain_bad=1, undecided=1)
    answer = value.classify(rows, "admit", "keep", ref)
    assert answer == {"a": {"unknown": 1}, "b": {"good": 1, "bad": 1}}
    with pytest.raises(ValueError, match="outcomes"):
        value.classify(rows, "admit", "keep", dict(ref, undecided=0))


def test_reordered_queue_keeps_distinct_uncertainties_and_omitted_cases():
    queue = [dict(name=str(i), rank=str(i)) for i in range(1, 55)]
    gains = dict(zip(("40", "51", "52", "53", "outside"), (1., 2., 4., 5.e-17, 8.), strict=True))
    comparison = dict(images=len(gains), free=[-7, 8], detail=[
        dict(name=k, free=[0, v], gain=v) for k, v in gains.items()])
    reports = {k: {"unknown": n} for k, n in (("1", 2), ("51", 1), ("54", 3), ("other", 1))}
    data = value.prioritize(queue, comparison, reports)
    assert data["first"]["either"] == 2 and data["first"]["undecided_calls"] == 2
    assert data["rest"]["changing_images"] == 2 and data["rest"]["undecided_images"] == 2
    assert data["rest"]["undecided_calls"] == 4 and data["rest"]["either"] == 3
    assert data["rest"]["max_removed_pp"] == 6
    assert [r["rank"] for r in data["rest"]["priority"]] == [52, 51, 54]
    assert data["outside"]["max_removed_pp"] == 8 and not data["outside"]["priority"]
    with pytest.raises(ValueError, match="Duplicate"):
        value.prioritize(queue + [queue[-1]], comparison, reports)
    with pytest.raises(ValueError, match="weights"):
        value.prioritize(queue, dict(comparison, free=[0, 8]), reports)
    with pytest.raises(ValueError, match="bounds"):
        value.prioritize(queue, dict(comparison, detail=comparison["detail"] * 2), reports)


def test_calculator_must_match_the_issued_digest_before_reading_rows(tmp_path):
    path = tmp_path / "verification.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="receipt"):
        value.run(path, "0"*64, None, None, None)
