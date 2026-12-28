"""Regression tests without survey data for current-frame scattering features."""

import copy

import numpy as np
import pytest

from ml.eval import coc_scatter as trial


def test_excluded_pixels_never_contribute_to_either_grid():
    rng = np.random.default_rng(123)
    raw = rng.integers(0, 256, size=(512, 512, 3), dtype=np.uint8)
    active = np.zeros((512, 512), dtype=bool)
    active[48:-48, 56:-56] = True
    a = trial.features(raw, active)
    raw[~active] = 255
    b = trial.features(raw, active)
    for k, columns in trial.ARMS.items():
        assert len(a[k]) == len(columns) and np.array_equal(a[k], b[k])
    active[0, 0] = True
    with pytest.raises(ValueError, match="grid"):
        trial.features(raw, active)


def test_small_glare_has_positive_drop_without_uniform_texture_artifacts():
    rgb = np.full((128, 128, 3), 0.4)
    mask = np.ones((128, 128), dtype=bool)
    flat = trial.summarize(rgb, mask)
    assert np.max(abs(flat[-len(trial.DETAIL) :])) < 1.0e-9
    rgb[60:68, 60:68] = 0.95
    glare = dict(zip(trial.ARMS["native"], trial.summarize(rgb, mask), strict=True))
    assert glare["peak_radius"] < 0.05 and glare["local_drop"] > 0.18


def dataset():
    rows, features = [], {}
    rng = np.random.default_rng(61)
    for i in range(100):
        name = f"image-{i}"
        rows.append(
            {
                "name": name,
                "episode": str(i // 2),
                "fold": i // 20,
                "gate": ("low", "high", "ambiguous")[i % 3],
                "prospective": {"texture": False},
                "scores": {"texture": 0.0},
            }
        )
        features[name] = {k: rng.normal(size=len(v)) for k, v in trial.ARMS.items()}
    return rows, features


def test_assessment_outcomes_cannot_move_their_own_scores_or_cutoff():
    rows, features = dataset()
    changed = copy.deepcopy(rows)
    for r in changed[:20]:
        r["gate"] = "high"
    fits, cuts = trial.assess(rows, features)
    new_fits, new_cuts = trial.assess(changed, features)
    assert cuts[0] == new_cuts[0] and len(fits) == 15
    assert [r["scores"] for r in rows[:20]] == [r["scores"] for r in changed[:20]]
    assert [f for f in fits if 0 in f["omitted"]] == [f for f in new_fits if 0 in f["omitted"]]
    for spec in fits:
        names = {r["name"] for r in rows if r["fold"] not in spec["omitted"] and r["gate"] != "ambiguous"}
        assert set(spec["training"]) == names


def test_duplicate_exposure_and_split_episode_fail_closed():
    rows, features = dataset()
    with pytest.raises(ValueError, match="repeated"):
        trial.assess(rows + [rows[-1]], features)
    rows[0]["episode"] = rows[-1]["episode"]
    with pytest.raises(ValueError, match="overlap"):
        trial.assess(rows, features)
