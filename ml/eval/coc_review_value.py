"""Re-rank the frozen 248-image list for each screened cloud comparison.

Camera error and the classification of a report as bad have different
annotation requirements. This uses existing development counts only. It
never reads an image, conditions on a draft label, or changes admission.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import io
import math
from pathlib import Path

from ml.eval import coc_campaign as c, coc_review_score, coc_repeatability

TOL = 1e-9  # pp per image, discards floating-point remnants of a flat loss


def classify(rows, field, arm, reference):
    """Count individually undecided calls. Keep zero-known-sky cases here."""
    result = defaultdict(Counter)
    for row in rows:
        if arm not in row[field]:
            continue
        _, prediction, total = row["camera"]
        label = coc_repeatability.truth_bounds(row["counts"], row["support"], Fraction(prediction, total))
        result[row["name"]][label] += 1
    overall = sum(result.values(), Counter())
    c.require([overall[k] for k in ("good", "bad", "unknown")] ==
              [reference[k] for k in ("certain_good", "certain_bad", "undecided")],
              "Report outcomes changed")
    return result


def prioritize(ordered, comparison, reports):
    ranks = {row["name"]: int(row["rank"]) for row in ordered}
    c.require(len(ordered) == len(ranks) and sorted(ranks.values()) == list(range(1, 1+len(ranks))),
              "Duplicate rank or exposure")
    gains = {}
    for item in comparison["detail"]:
        lo, hi = item["free"]
        c.require(item["name"] not in gains and math.isfinite(hi-lo)
                  and hi >= lo and abs(hi-lo-item["gain"]) < TOL, "Invalid per-image bounds")
        gains[item["name"]] = hi-lo
    width = comparison["free"][1]-comparison["free"][0]
    c.require(abs(math.fsum(gains.values())-width) < TOL, "Unequal comparison weights")
    rows = []
    for name in sorted(set(gains) | set(reports) | set(ranks)):
        rank = ranks.get(name)
        cohort = "outside" if rank is None else "first" if rank <= 50 else "rest"
        rows.append(dict(cohort=cohort, rank=rank, gain=gains.get(name, 0.),
                         unresolved=reports.get(name, {}).get("unknown", 0)))

    def section(part):
        candidates = [r for r in part if r["gain"] > TOL]
        useful = [r for r in part if r["unresolved"] or r["gain"] > TOL]
        order = sorted(useful, key=lambda r: (-r["gain"] if r["gain"] > TOL else 0,
                                               -r["unresolved"], r["rank"] or 0))
        return dict(changing_images=len(candidates),
                    max_removed_pp=math.fsum(r["gain"] for r in candidates),
                    undecided_images=sum(bool(r["unresolved"]) for r in part),
                    undecided_calls=sum(r["unresolved"] for r in part), either=len(useful),
                    priority=[r for r in order if r["rank"] is not None])

    return dict(free=comparison["free"], images=comparison["images"], width=width,
                **{k: section([r for r in rows if r["cohort"] == k]) for k in ("first", "rest", "outside")})


def run(verification, verification_sha256, priority, joint, warnings):
    blob = verification.read_bytes()
    c.require(c.digest(blob) == verification_sha256, "Unexpected score receipt")
    receipt = c.load_json(blob)
    inputs = receipt["inputs"]
    raw = priority.read_bytes()
    c.require(c.digest(raw) == inputs["order"] == c.ORDER and inputs["revision"] == c.REVISION
              and receipt["dev_only"] is True and receipt["training_approved"] is False
              and receipt["runtime_eligible"] is False, "Changed priority or study")
    ordered = list(csv.DictReader(io.StringIO(raw.decode())))
    result = {}
    for key, path, field, arm in (("joint", joint, "kept", "repeat_veto"),
                                  ("warnings", warnings, "admit", "screen")):
        blob = path.read_bytes()
        c.require(c.digest(blob) == inputs[key], "Different policy or report set")
        history = c.load_json(blob)
        comparison = history["comparison"] if key == "warnings" else history["mae_change"][arm]
        coc_review_score.admitted(history, field, arm, comparison)
        reports = classify(history["rows"], field, arm, history["reports"][arm])
        result[arm] = prioritize(ordered, comparison, reports)
    return dict(dev_only=True, training_approved=False, runtime_eligible=False, final_test_used=False,
                verification=verification_sha256, source=c.digest(Path(__file__).read_bytes()),
                tolerance_pp=TOL, policies=result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("verification", "priority", "joint", "warnings", "out"):
        cli.add_argument("--"+k, type=Path, required=True)
    cli.add_argument("--verification-sha256", required=True)
    args = vars(cli.parse_args())
    path = args.pop("out")
    c.save(path, run(**args))
