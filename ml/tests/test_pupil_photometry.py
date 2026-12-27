"""A paired fit may update widths, never membership or astrometry."""

import pytest

from ml.eval.bge import pupil_photometry as study


def star(x, width=13.0, radius=20.0, group=2):
    return dict(x=x, y=40.0, r=radius, hfr_px=width, group=group)


def test_mutual_pair_keeps_positions_and_input_immutable():
    old = [star(35.0), star(55.0), star(101.0)]
    joint = [star(35.2, 15.0), star(54.6, 14.0)]
    target = [star(35.0, 15.0), star(55.0, 14.0), star(101.0)]
    assert study.paired_widths(old, joint) == target
    assert study.paired_widths(old[::-1], joint[::-1]) == target[::-1]
    assert [p["hfr_px"] for p in old] == [13.0] * 3


@pytest.mark.parametrize(
    "catalogue",
    [
        [star(35.0)],
        [star(35.0), star(57.0)],
        [star(35.0), star(55.0, radius=17.0)],
        [star(35.0), star(55.0), star(55.4)],
    ],
)
def test_ambiguous_counterpart_retains_both_original_widths(catalogue):
    assert (
        study.paired_widths(catalogue, [star(35.0, 14.0), star(55.0, 14.0)])
        == catalogue
    )


@pytest.mark.parametrize(
    "joint",
    [
        [star(35.0, 15.0, group=1), star(55.0, 14.0)],
        [star(35.0, 15.0), star(55.0, 14.0), star(75.0, 15.0)],
        [star(35.0, 15.0)],
    ],
)
def test_unpaired_or_crowded_fit_makes_no_changes(joint):
    old = [star(35.0), star(55.0)]
    assert study.paired_widths(old, joint) == old


def test_change_audit_records_gains_and_losses_separately():
    old = dict(
        raw=[star(35.0, 14.0), star(55.0)],
        proposed=dict(width=[(0, 0, 1.0, 0.05), (1, 1, 1.0, 0.25)]),
    )
    new = dict(
        raw=old["raw"][::-1], proposed=dict(width=[(0, 0, 1.0, 0.3), (1, 1, 1.0, 0.02)])
    )
    with pytest.raises(ValueError, match="Non-photometric"):
        study.changes(old, new)
    new["raw"] = [star(35.0), star(55.0, 14.0)]
    assert study.changes(old, new) == dict(changed=2, improved=1, lost=1)


def test_pair_stress_reproduces_underestimated_radial_widths():
    row = study.trial(1726460102, 15, 26, 1.0, 1.0)
    assert row["changes"][2] == dict(changed=12, improved=10, lost=0)
    assert row["paired"]["growth"]["verified"] == 1
    assert row["paired"]["static"]["decline"] == 1
