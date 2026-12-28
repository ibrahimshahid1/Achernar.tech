"""Development-only single-frame abstention after a complete loss of history."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_area_bounds as area
from ml.eval import coc_campaign as campaign
from ml.eval import coc_repeatability as repeat
from ml.eval import coc_reporting_bounds as bounds

ROWS = "6b7d5d691a5cfcb416685a879af1ebd47c84333227937b7811c7a48aae590985"
DESIGN = "16390c54f4622cfd67ae9f61b9361d925a35761ec0a8e3e61b261c3384eacc09"
ARMS = ("registered", "cold_existing")
PRIMARY = "q3_span100"
LOOSE = "q1_span100"


def combine(calls, arm):
    """Use only the numerical outputs permitted by the pre-existing checks."""
    if arm not in ARMS:
        raise ValueError("Unexpected history mode")
    records = []
    reasons = Counter()
    for r in calls:
        outcome = r["outcomes"][arm]
        p = outcome["estimate_counts"]
        if (p is None) != bool(outcome["abstain"]):
            raise ValueError("Inconsistent abstention")
        if p is not None and (
            len(p) != 2 or any(type(x) is not int for x in p) or not 0 <= p[0] <= p[1] <= 128**2 or not p[1]
        ):
            raise ValueError("Invalid estimate")
        if p is not None and (
            r["current"] is None
            or p[1] != r["current"]["visible"]
            or (arm == "cold_existing" and p[0] != r["current"]["current_cloud"])
        ):
            raise ValueError("Inconsistent current camera")
        records.append(
            {
                "name": r["name"],
                "group": r["episode"],
                "seed": r["seed"],
                "history": "missing" if arm == "cold_existing" else r["original_history"],
                # combine reads the guarded cloud numerator and visible denominator.
                "camera": [r["current"]["current_cloud"], *p] if p is not None else None,
                "admit": ["screen"] if p is not None else [],
            }
        )
        reasons.update(outcome["abstain"])
    return {
        "predictions": {
            f"q{q}_span{span}": repeat.combine(records, q, span)
            for q in repeat.QUORUMS
            for span in repeat.SPREADS
        },
        "support": sum(bool(r["admit"]) for r in records),
        "reasons": dict(reasons),
    }


def image(calls):
    """Fix each decision before attaching the common survey evidence."""
    decisions = {k: combine(calls, k) for k in ARMS}
    first = calls[0]
    keys = ("name", "episode", "fold", "counts", "support", "gate", "original_history")
    if any(any(r[k] != first[k] for k in keys) for r in calls):
        raise ValueError("Image, history or truth changed")
    counts, support = first["counts"], first["support"]
    if first["gate"] == "missing":
        if counts is not None or support is not None or any(d["support"] for d in decisions.values()):
            raise ValueError("Invalid missing camera")
    elif area.bounds(counts, support)["gate"] != first["gate"]:
        raise ValueError("Wrong obstruction proof")
    # A three-way median is one of the original finite-grid predictions.
    issued = [
        (k, d["predictions"][PRIMARY]) for k, d in decisions.items() if d["predictions"][PRIMARY] is not None
    ]
    delta = [0]
    if issued:
        options = bounds.outcomes(counts, support, [(p.numerator, p.denominator) for _, p in issued])
        delta = [
            sum(v if k == "cold_existing" else -v for (k, _), v in zip(issued, row, strict=True))
            for row in options
        ]
    for d in decisions.values():
        d["predictions"] = {
            k: {"ratio": [p.numerator, p.denominator], "truth": repeat.truth_bounds(counts, support, p)}
            for k, p in d["predictions"].items()
            if p is not None
        }
    return {
        **{k: first[k] for k in keys},
        "modes": decisions,
        "cold_minus_registered_bad": [min(delta), max(delta)],
    }


def describe(rows, mode, key):
    chosen = [r for r in rows if key in r["modes"][mode]["predictions"]]
    truth = Counter(r["modes"][mode]["predictions"][key]["truth"] for r in chosen)
    return {
        "issued": len(chosen),
        "episodes": len({r["episode"] for r in chosen}),
        "definite_high": sum(r["gate"] == "high" for r in chosen),
        "good": truth["good"],
        "bad": truth["bad"],
        "unknown": truth["unknown"],
        "by_history": dict(Counter(r["original_history"] for r in chosen)),
    }


def summarize(rows):
    modes = {}
    for mode in ARMS:
        lost = [
            r
            for r in rows
            if LOOSE in r["modes"][mode]["predictions"] and PRIMARY not in r["modes"][mode]["predictions"]
        ]
        modes[mode] = {
            "policies": {
                f"q{q}_span{s}": describe(rows, mode, f"q{q}_span{s}")
                for q in repeat.QUORUMS
                for s in repeat.SPREADS
            },
            "lost_to_unanimity": describe(lost, mode, LOOSE),
            "veto_reasons_in_lost": dict(
                sum((Counter(r["modes"][mode]["reasons"]) for r in lost), Counter())
            ),
        }
    old, new = ({r["name"] for r in rows if PRIMARY in r["modes"][k]["predictions"]} for k in ARMS)
    bad = [sum(r["cold_minus_registered_bad"][i] for r in rows) for i in range(2)]
    return {
        "modes": modes,
        "primary": PRIMARY,
        "added": len(new - old),
        "withdrawn": len(old - new),
        "bad_change": bad,
        "good_change": [len(new) - len(old) - v for v in reversed(bad)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("rows", "design", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    args = parser.parse_args()
    data = args.rows.read_bytes()
    if campaign.digest(data) != ROWS or sha256_file(args.design) != DESIGN:
        raise ValueError("Wrong cold-start replay or study design")
    groups = defaultdict(list)
    for r in json.loads(data):
        groups[r["name"]].append(r)
    rows = [image(v) for _, v in sorted(groups.items())]
    if len(rows) != 645 or len({r["episode"] for r in rows}) != 137:
        raise ValueError("Wrong public cohort")
    campaign.save(
        args.out,
        {
            "dev_only": True,
            "runtime_eligible": False,
            "final_test_used": False,
            "training_approved": False,
            "post_hoc": True,
            "input": ROWS,
            "design": DESIGN,
            "code": {
                p.name: sha256_file(p) for p in (Path(__file__), Path(bounds.__file__), Path(repeat.__file__))
            },
            "summary": summarize(rows),
            "rows": rows,
        },
    )


if __name__ == "__main__":
    main()
