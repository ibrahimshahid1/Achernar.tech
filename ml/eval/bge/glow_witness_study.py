"""Replay the immutable mirrored pupil gates with synthetic guide catalogs."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import glow_witness as witness


ARCHIVE_DIGESTS = {
    "protocol.json": "70c830213b2e4bf542cb816d1c916d113620baa95f78a54bc486dc4cfebde293",
    "rows.jsonl": "8421dc5f99fbd9b1a8982c0e64eb3a848472ac19499779c834ce2af704b7fdf0",
}
POLICIES = {
    "strict": ("baseline", "adaptive_retained"),
    "fallback": ("candidate", "adaptive_retained"),
    "mandatory_left": ("baseline", "left_retained"),
}
FAULTS = ("nominal", "missing_epoch", "missing_id", "nonfinite", "inconsistent", "out_of_bound")
DIFFERENTIALS = (-1.25, -.25, .25, 1.25)
REFERENCE_CENTERS = ((148., 202.), (340., 164.), (215., 279.), (310., 310.), (178., 359.))


def archived_rows(path):
    blobs = {name: (path / name).read_bytes() for name in ARCHIVE_DIGESTS}
    if {name: sha256(data).hexdigest() for name, data in blobs.items()} != ARCHIVE_DIGESTS:
        raise ValueError("The archived mirrored protocol or decision rows differ from the pinned bytes")
    return [json.loads(line) for line in blobs["rows.jsonl"].splitlines()]


def _archived_pointing(seed, side):
    """Replay the frozen glow_recovery trial dither and independent prior draws."""
    rng = np.random.default_rng([seed, 34588])
    rng.uniform(3.7, 4.3)  # Focus step
    rng.uniform(1.15, 1.65, 2)  # Seeing
    rng.uniform(.85, 1.06)  # Transmission
    dx, dy = rng.uniform(42., 46.), rng.uniform(-6., 6.)
    casts = {"left": (-dx, dy), "right": (dx, dy)}
    actual = {key: np.asarray(vector) + rng.uniform(-.25, .25, 2) for key, vector in casts.items()}
    for key, real in actual.items():
        theta = rng.uniform(0, 2 * np.pi)
        prior = real + rng.uniform(1.45, 2.25) * np.array([np.cos(theta), np.sin(theta)])
        if key == side:
            return real, prior
    raise ValueError("Missing archived direction")


def simulate_guides(seed, side, fault="nominal", differential_px=0.):
    """Guide noise is independent of pupil noise and paired across mirrors and labels."""
    if fault not in FAULTS:
        raise ValueError("Unexpected guide scenario")
    actual, prior = _archived_pointing(seed, side)
    differential = np.array([differential_px, 0.])
    rng = np.random.default_rng([seed, 675324, int(side == "right")])
    noise = rng.uniform(-witness.POSITION_ERROR_PX, witness.POSITION_ERROR_PX, (2, 5, 2))
    first = dict(zip(witness.REFERENCE_IDS, map(tuple, REFERENCE_CENTERS + noise[0])))
    second = dict(zip(witness.REFERENCE_IDS, map(tuple, REFERENCE_CENTERS + actual + differential + noise[1])))
    bad_id = witness.REFERENCE_IDS[-1]
    if fault == "missing_epoch":
        second = None
    elif fault == "missing_id":
        del second[bad_id]
    elif fault == "nonfinite":
        second[bad_id] = (float("nan"), second[bad_id][1])
    elif fault == "inconsistent":
        x, y = second[bad_id]
        second[bad_id] = (x, y + 1.50)
    elif fault == "out_of_bound":
        second = {key: (x, y + 6.) for key, (x, y) in second.items()}
    return first, second, tuple(prior + differential)


def _metrics(arm, accepted):
    score = arm["score"]
    decision = arm["decision"]
    return {
        "rows": 1,
        "truth_pupils": score["truth"],
        "truth_targets": score["target_truth"],
        "first_accurate": score["first_accurate"],
        "target_first": score["target_first"],
        "field_accepted": int(accepted),
        "fields_correct": score["correct"] if accepted else 0,
        "fields_wrong": score["wrong"] if accepted else 0,
        "fields_identical_alias": score["ambiguous"] if accepted else 0,
        "valid_votes_admitted": score["valid_votes"] if accepted else 0,
        "wrong_votes_admitted": score["wrong_votes"] if accepted else 0,
        "correct_masked_admissions": score.get("restored", 0) if accepted else 0,
        "wrong_masked_admissions": score["wrong_restored"] if accepted else 0,
        "masked_hypotheses_admitted": len(decision["masked_hypotheses"]) if accepted else 0,
        "target_restored": score["target_restored"] if accepted else 0,
        "target_total": score["target_total"] if accepted else score["target_first"],
        "total_accurate": score["total_accurate"] if accepted else score["first_accurate"],
        "total_added": score["total_added"] if accepted else 0,
        "first_accurate_lost": score["total_lost"] if accepted else 0,
        "total_extra": score["total_extra"] if accepted else score["first_extra"],
        "first_extra": score["first_extra"],
        "unmatched_first_raw": score["unmatched_first"],
        "unmatched_second_raw": score["unmatched_second"],
        "additional_science_exposures": arm["added_exposures"],
        "exposure_readout_s": arm["exposure_readout_s"],
        "command_motion_px": arm["command_motion_px"],
        "catalog_measurements": arm["detections"],
    }


def replay(rows):
    for row in rows:
        for label, (variant, arm_name) in POLICIES.items():
            case = row[variant]
            arm = case["arms"][arm_name]
            decision = arm["decision"]
            original_accept = decision is not None and decision["accepted"]
            reasons = [("raw", "science_gate_accepted" if original_accept else "science_gate_inactive",
                        None, _metrics(arm, original_accept))]
            conditions = [(fault, fault, 0.) for fault in FAULTS]
            if case["cohort"] == "paired_alias":
                conditions.extend((f"differential_{value:+.2f}px", "nominal", value) for value in DIFFERENTIALS)
            for name, fault, differential in conditions:
                if original_accept:
                    a, b, prior = simulate_guides(row["seed"], arm["side"], fault, differential)
                    result = witness.corroborate(a, b, external_xy=prior, pupil_xy=arm["translation_xy"],
                                                 pupil_refined=arm["refinement"]["reason"] == "refined")
                else:
                    result = witness.Witness("science_gate_inactive")
                metrics = _metrics(arm, result.accepted)
                metrics["field_vetoes"] = int(original_accept and not result.accepted)
                metrics["guide_catalogs_required_for_shots"] = 2 * arm["added_exposures"]
                metrics["guide_positions_required_for_shots"] = 2 * len(witness.REFERENCE_IDS) * arm["added_exposures"]
                metrics["guide_pairs_evaluated"] = int(original_accept)
                reasons.append((name, result.reason, result, metrics))
            encoded = json.dumps(arm, sort_keys=True, separators=(",", ":"))
            yield {
                "seed": row["seed"], "orientation": row["orientation"], "mask_side": case["mask_side"],
                "cohort": case["cohort"], "mode": case["mode"], "policy": label, "shot_side": arm["side"],
                "science_inputs": arm["inputs"], "archived_arm_sha256": sha256(encoded.encode()).hexdigest(),
                "translation_xy": arm.get("translation_xy"), "science_decision": decision,
                "pupil_refinement": arm.get("refinement"),
                "outcomes": {scenario: {"reason": reason, "guide": asdict(result) if result else None, "score": scores}
                             for scenario, reason, result, scores in reasons},
            }


def summarize(rows):
    totals = defaultdict(Counter)
    reasons = defaultdict(Counter)
    for row in rows:
        for scenario, case in row["outcomes"].items():
            group = "/".join((row["policy"], row["cohort"], row["mode"], scenario))
            totals[group].update(case["score"])
            reasons[group][case["reason"]] += 1
    return {group: dict(scores=dict(total), reasons=dict(reasons[group]))
            for group, total in sorted(totals.items())}


def verify_aliases(rows):
    controls = {(r["seed"], r["orientation"], r["policy"]): r for r in rows
                if r["cohort"] == "strip" and r["mode"] == "focus_pointing"}
    aliases = [r for r in rows if r["cohort"] == "paired_alias"]
    if len(aliases) != 48:
        raise ValueError("Expected 16 exact aliases per policy")
    for alias in aliases:
        real = controls[alias["seed"], alias["orientation"], alias["policy"]]
        for key in ("science_inputs", "shot_side", "science_decision", "translation_xy"):
            if alias[key] != real[key]:
                raise ValueError(f"Alias differs from the real pupil field in {key}")
        for name in ("raw", *FAULTS):
            for key in ("reason", "guide"):
                if alias["outcomes"][name][key] != real["outcomes"][name][key]:
                    raise ValueError(f"Alias differs from the real pupil field under {name}")


def run(previous, output):
    rows = list(replay(archived_rows(previous)))
    verify_aliases(rows)
    output.mkdir()
    protocol = {
        "dev_only": True,
        "runtime_eligible": False,
        "archived_run": str(previous),
        "archived_digests": ARCHIVE_DIGESTS,
        "independent_layouts": len({r["seed"] for r in rows}),
        "archived_cases": len(rows) // len(POLICIES),
        "policies": POLICIES,
        "faults": FAULTS,
        "alias_differentials_x_px": DIFFERENTIALS,
        "guide_position_error_px_per_axis_per_epoch": witness.POSITION_ERROR_PX,
        "pupil_allowance_px_per_axis": witness.PUPIL_ALLOWANCE_PX,
        "external_pointing_radial_bound_px": witness.POINTING_BOUND_PX,
        "sources": {path.name: sha256(path.read_bytes()).hexdigest()
                    for path in (Path(__file__), Path(witness.__file__))},
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    (output / "summary.json").write_text(json.dumps(summarize(rows), indent=2, sort_keys=True, allow_nan=False) + "\n")
    with (output / "rows.jsonl").open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--previous", type=Path, required=True)
    args = parser.parse_args()
    run(args.previous, args.output)
