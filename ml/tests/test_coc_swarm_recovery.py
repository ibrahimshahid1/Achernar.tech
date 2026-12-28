"""Recovery of survey-supported endpoints without assigning any open pixel."""
import copy

import pytest

from ml.eval import coc_swarm_recovery as recovery


def example():
    # A single-frame estimate of 0 and a temporal estimate of 1 make the
    # loss difference affine. All endpoints can be calculated by hand.
    part = dict(predictions=[[0, 1, 1, .5]], counts=[60, 30, 0], support=100, before=[10., 20.])
    table = [[20, 0, 0, 0], [0, 20, 0, 0], [0, 0, 0, 0]]
    return part, {k: copy.deepcopy(table) for k in recovery.METHODS}


def test_exchange_and_abstention_compare_only_matching_pixels():
    part, tables = example()
    tables["complete"] = [[18, 2, 0, 0], [2, 18, 0, 0], [0]*4]
    tables["supported"] = [[20, 0, 0, 0], [0, 0, 0, 20], [0]*4]
    row = recovery.evaluate(part, tables)
    assert row["masked"] == pytest.approx([-10., 40.])
    assert row["survey"] == pytest.approx([10., 20.])
    complete = row["methods"]["complete"]
    assert complete["wrong"] == 4 and complete["trials"]["0"]["excess_pp"] == 0.
    answer = recovery.aggregate([row], [-2., 22.])
    assert answer["masked"] == pytest.approx([-22., 42.])
    supported = answer["methods"]["supported"]
    assert supported["assigned"] == 20
    assert supported["reference"] == pytest.approx([-2., 42.])
    assert supported["trials"]["0"]["range"] == pytest.approx(supported["reference"])
    assert supported["trials"]["0"]["excludes_endpoint"] == 0


def test_budget_and_false_tightening_can_cancel_across_images():
    examples = []
    for clear, cloud in (([18, 2, 0, 0], [0, 20, 0, 0]), ([20, 0, 0, 0], [2, 18, 0, 0])):
        part, tables = example()
        tables["complete"] = [clear, cloud, [0]*4]
        examples.append(recovery.evaluate(part, tables))
    summary = recovery.aggregate(examples, [20., 40.])
    trials = summary["methods"]["complete"]["trials"]
    assert trials["0"]["range"] == pytest.approx([20., 40.])
    assert trials["0"]["excludes_endpoint"] == trials["0"]["excludes_sky_endpoint"] == 2
    assert trials["0"]["excess_pp"] == pytest.approx(4.)
    assert trials["5"]["excess_pp"] == trials["5"]["errors_over_budget"] == 0.
    assert trials["5"]["range"] == pytest.approx([16., 44.])


def test_known_disjoint_restoration_and_reject_different_controls():
    part, tables = example()
    tables["complete"] = [[0, 20, 0, 0], [0, 20, 0, 0], [0]*4]
    row = recovery.evaluate(part, tables)
    assert row["methods"]["complete"]["trials"]["10"]["disjoint"]
    tables["strict"][0][3] = 13
    with pytest.raises(ValueError, match="Different control"):
        recovery.evaluate(part, tables)
    tables["strict"][0][3] = -1
    with pytest.raises(ValueError, match="Invalid concealed"):
        recovery.evaluate(part, tables)
    part["counts"] = [20, 20, 0]
    with pytest.raises(ValueError, match="fixed visible"):
        recovery.evaluate(part, tables)


def test_control_without_visible_anchor_leaves_other_reports_and_weights_unchanged():
    part, tables = example()
    # Three nonempty rows in a 51-image roster. Two share a pilot date.
    frames, records = {}, {}
    for rank in range(1, 52):
        episode = "first" if rank <= 50 else "new"
        tables_for_frame = tables if rank in (1, 2, 51) else {k: [[0]*4]*3 for k in tables}
        records[rank] = dict(episode=episode, rank=rank, original=part["counts"], support=part["support"],
                             hidden={"complete": tables_for_frame["complete"]})
        frames[rank] = dict(episode=episode, rank=rank, matrix=tables_for_frame,
                            anchors=[0, 0, 4] if rank == 2 else [3, 1, 0],
                            hidden=[0, sum(map(sum, tables_for_frame["complete"])), 0, 0])
    study = dict(free=[-18., 21.], parts=dict.fromkeys(records, part))
    groups = recovery.check(study, frames, records)
    assert [groups[g]["images"] for g in ("all", "pilot", "additional", "other_episodes")] == [2, 1, 1, 1]
    assert groups["all"]["masked"] == pytest.approx([-58., 61.])
    assert groups["additional"]["methods"]["complete"]["trials"]["0"]["range"] == pytest.approx(study["free"])
    frames[2]["rank"] = 3
    with pytest.raises(ValueError, match="Inconsistent control"):
        recovery.check(study, frames, records)


def test_flat_predictions_can_still_distort_cloud_bounds():
    part, tables = example()
    part.update(predictions=[[1, 1, 2, .5]], before=[0., 0.])
    tables["complete"] = [[0, 0, 20, 0], [0, 20, 0, 0], [0]*4]
    result = recovery.evaluate(part, tables)["methods"]["complete"]["trials"]["0"]
    assert result["excess_pp"] == 0 and result["sky_shift_pp"] > 0.
    assert result["errors_over_budget"]
