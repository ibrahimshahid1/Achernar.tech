from collections import Counter
from itertools import islice
import json

import pytest

from ml.eval.bge import reserve_focus_validation as study
from ml.eval.bge import trajectory_focus as sim


def test_new_bank_is_disjoint_and_balanced():
    assert len(study.SEEDS) == 8
    assert not set(study.SEEDS) & set(sim.SEEDS)
    assert Counter(map(study.directions, study.SEEDS)) == {
        (1, 1): 2, (-1, 1): 2, (1, -1): 2, (-1, -1): 2,
    }
    for seed in study.SEEDS:
        _, exposures = study.scan(seed, 300)
        assert all(r["commanded"] == r["applied"] and r["direction"] == 1 for r in exposures)


def test_general_seed_optical_scorer_matches_the_existing_one_exactly():
    seed = sim.SEEDS[0]
    scene = study.optical.world("all", seed, "pupil_asymmetric")
    position, arrival = 9980, 83624
    original = study.optical.optical_pair(("all", seed, scene.field.name, 300), arrival, position)
    assert study.optical_pair(scene, arrival, position) == original


def test_a_reserve_decision_must_reach_the_predicted_edge():
    seed = study.SEEDS[0]
    history, observations = study.scan(seed, 0)
    for i, _ in enumerate(islice(observations, 24)):
        history.frames.append(str(i))
    choice = study.reserve_focus.Choice(9980, study.CANDIDATE, 8)
    with pytest.raises(ValueError, match="budget edge"):
        study.score(study.case_scene(seed, "compact_gaussian"), choice, history)


def test_validation_rejects_modified_generation_or_scoring_dependencies():
    original = json.loads(json.dumps(study.design()))
    identity = study.verify_design(original)
    assert identity["generation_source_sha256"] == identity["assessment_source_sha256"]
    for name in ("reserve_focus_validation.py", "scenarios.py"):
        changed = json.loads(json.dumps(original))
        changed["sources"][name] = "0" * 64
        with pytest.raises(ValueError, match="same frozen validation source"):
            study.verify_design(changed)
