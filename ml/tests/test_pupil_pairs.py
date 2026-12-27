"""Scoring and motion controls for blended stellar pupils."""

from ml.eval.bge import pupil_pairs as study


def test_pair_requires_two_distinct_truths_and_accurate_widths():
    v = study.scores(
        dict(
            width=[
                (0, 0, 0.0, 0.01),
                (1, 1, 0.0, 0.20),
                (2, 2, 0.0, 0.01),
                (3, 3, 0.0, -0.1),
                (4, 4, 0.0, 0.0),
            ],
            miss=1,
        )
    )
    assert v["both"] == 2 and v["both_accurate"] == 1
    assert v["secondary"] == 2 and v["matched"] == 5 and v["unmatched"] == 1


def test_fixed_pair_positions_and_distinct_noise_draws():
    frames = list(study.images(1726443901, 0, 34, 0.35, 3.0))
    assert all(len(f.sources) == 12 and f.metadata["split"] == "dev" for f in frames)
    assert len({f.input_hashes()["image"] for f in frames}) == 3
    assert len({tuple((s.x, s.y, s.flux) for s in f.sources) for f in frames}) == 1
    assert [f.sources[0].psf["r_out_px"] for f in frames] == [34, 34, 38]


def test_overlapping_rims_resolve_without_an_input_catalog():
    row = study.trial(1726443902, 0, 26, 1.0, 1.6)
    assert row["first"]["both_accurate"] >= 3
    assert row["static"]["decline"] == row["growth"]["correct"] == 1
    assert row["growth"]["unconfirmed"] == 0
    assert row["static"]["false"] == row["growth"]["false"] == 0


def test_cross_frame_error_cannot_claim_confirmed_identity():
    def observation(ids):
        return dict(
            raw=[dict(x=12 * j, y=10, hfr_px=11) for j in range(3)],
            proposed=dict(width=[(i, j, 0.0, 0.0) for i, j in enumerate(ids)]),
        )

    path = study.compare(observation([1, 3, 4]), observation([0, 3, 4]), False)
    assert path["links"] == 3 and path["unconfirmed"] == 1 and path["decline"] == 1
