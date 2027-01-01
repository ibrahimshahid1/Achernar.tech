"""Matched-coverage KHOnet audit. Ranks are retrospective, never runtime gates."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import numpy as np

from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval import coc_calibration_warnings as warning, coc_kho_metrics as kho
from ml.eval.coc_point_review import ROSTER
from ml.eval.coc_repeatability import truth_bounds

COVERAGE = (10, 25, 50, 75, 90, 100)
RULES = ("raw", "temperature", "distance", "worst_seed")


def reliability(members):
    """Larger values always favor keeping a call. Require three valid seeds."""
    if len(members) != 3 or any(v["visible"] <= 0 for v in members):
        raise ValueError("Invalid visible support")
    if any(not 0 <= v[k][a] <= v["visible"] for v in members
           for k in ("low", "cloud") for a in ("bounded", "temperature")):
        raise ValueError("Invalid pixel counts")
    if any(v["cloud"]["bounded"] != v["cloud"]["temperature"] for v in members):
        raise ValueError("Changed cloud prediction")
    fractions = [Fraction(v["cloud"]["bounded"], v["visible"]) for v in members]
    margin = median(fractions) - Fraction(1, 2)
    sign = 1 if margin > 0 else -1
    scores = {name: -median(Fraction(v["low"][arm], v["visible"]) for v in members)
              for name, arm in (("raw", "bounded"), ("temperature", "temperature"))}
    return margin > 0, {**scores, "distance": abs(margin),
                        "worst_seed": min(sign * (f - Fraction(1, 2)) for f in fractions)}


def collect(root):
    receipt = warning.score.read(root / "receipt.json", warning.EXTERNAL_RECEIPT)
    sources = []
    for seed in warning.folds.SEEDS:
        path = root / f"{seed}.jsonl"
        records = path.read_bytes()
        if sha256(records).hexdigest() != receipt["seeds"][str(seed)]["counts"]:
            raise ValueError("Changed input")
        sources.append({v["id"]: v for v in map(json.loads, records.splitlines())})
    rows = []
    for ref in warning.external_rows(root, receipt):
        name = ref["name"]
        date = datetime.strptime(kho.FILENAME.fullmatch(name)[1], "%Y%m%d_%H%M%S").date()
        cloudy, scores = reliability([m[name] for m in sources])
        if ref["cloudy"] != cloudy:
            raise ValueError("Changed image call")
        rows.append(dict(scores=scores, prediction=cloudy, label=ref["label"] == "CloudyNoAurora",
                         date=date, tie=sha256(name.encode()).digest()))
    if len(rows) != 13525 or sum(r["label"] for r in rows) != 9827:
        raise ValueError("Unexpected KHOnet cohort")
    return rows


def keep(rows, rule, percent, stratified):
    retained = np.zeros(len(rows), dtype=bool)
    for group in ((False, True) if stratified else (None,)):
        order = sorted((i for i, r in enumerate(rows) if group is None or r["prediction"] == group),
                       key=lambda i: (-rows[i]["scores"][rule], rows[i]["tie"]))
        retained[order[:len(order)*percent//100]] = True
    return retained


def paired_by_date(values, dates, draws=2000):
    """Each bootstrap draw resamples entire dates with both frozen selection masks."""
    _, index = np.unique(dates, return_inverse=True)
    n = int(index.max()) + 1
    totals = np.stack([np.bincount(index, weights=v, minlength=n) for v in values], axis=1)
    rng = np.random.default_rng(135)
    boot = totals[rng.integers(n, size=(draws, n))].sum(axis=1)
    valid = boot[(boot[:, 1] > 0) & (boot[:, 3] > 0)]
    delta = 100*(valid[:, 0]/valid[:, 1] - valid[:, 2]/valid[:, 3])
    return dict(dates=n, usable=len(delta), draws=draws,
                percentile95_pp=np.percentile(delta, [2.5, 97.5]).tolist())


def forward(rows):
    """Freeze the ordering cut at the median on earlier dates, without labels."""
    dates = sorted(set(r["date"] for r in rows))
    split = dates[len(dates)//2]
    early = [r for r in rows if r["date"] < split]
    late = [r for r in rows if r["date"] >= split]
    results = {}
    for rule in RULES:
        def rank(r):
            return -r["scores"][rule], r["tie"]

        by_call = {}
        for call in (False, True):
            train = sorted(rank(r) for r in early if r["prediction"] == call)
            if len(train) < 2:
                raise ValueError("Missing early predicted class")
            threshold = train[len(train)//2]
            pool = [r for r in late if r["prediction"] == call]
            selected = [r for r in pool if rank(r) < threshold]
            by_call["cloudy" if call else "clear"] = dict(
                early=len(train), available=len(pool), retained=len(selected),
                errors=sum(r["label"] != call for r in selected),
                cutoff=str(-threshold[0]), tie=threshold[1].hex())
        results[rule] = by_call
    return dict(first_late_date=str(split), early=len(early), late=len(late),
                late_dates=len(dates)-len(dates)//2, by_method=results)


def risk_difference(only_candidate, only_reference):
    """Sharp bounds for identical estimates on the intersection of two selections."""
    left, right = (r["truth"] for r in (only_candidate, only_reference))
    fixed = left.get("bad", 0) - right.get("bad", 0)
    return [fixed - right.get("unknown", 0), fixed + left.get("unknown", 0)]


def transport(path, cutoff):
    """Apply frozen KHOnet cutoffs to existing Lenghu reports. No new approvals."""
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != ROSTER:
        raise ValueError("Changed Lenghu audit")
    rows = []
    for rec in map(json.loads, payload.splitlines()):
        if rec["reports"]["temperature"] is None:
            continue
        f = Fraction(*rec["reports"]["temperature"])
        members = rec["seed_margins"].values()
        if f != median(Fraction(x["cloud"], x["visible"]) for x in members):
            raise ValueError("Changed camera estimate")
        prediction = f > Fraction(1, 2)
        cut = cutoff["cloudy" if prediction else "clear"]
        distance = abs(f - Fraction(1, 2))
        tie = sha256(rec["name"].encode()).digest()
        keep_call = (-distance, tie) < (-Fraction(cut["cutoff"]), bytes.fromhex(cut["tie"]))
        low = median(Fraction(x["bounded_low"], x["visible"]) for x in members)
        rows.append(dict(tie=tie, prediction=prediction, retained=keep_call,
                         original=rec["reports"]["bounded"] is not None,
                         truth=truth_bounds(rec["counts"], rec["support"], f),
                         scores=dict(distance=distance, raw=-low)))
    if len(rows) != 70 or sum(r["original"] for r in rows) != 20:
        raise ValueError("Changed approved cohorts")

    def stats(pool):
        return dict(images=len(pool), cloudy=sum(r["prediction"] for r in pool),
                    truth=dict(Counter(r["truth"] for r in pool)))

    summary = {}
    for group, original in (("original", True), ("increment", False), ("all", None)):
        pool = [r for r in rows if original is None or r["original"] == original]
        summary[group] = dict(before=stats(pool), after=stats([r for r in pool if r["retained"]]))
    a, b = (keep(rows, k, 50, True) for k in ("distance", "raw"))
    for name, mask in (("only_distance", a & ~b), ("only_raw", b & ~a), ("shared", a & b)):
        summary[name] = stats([r for r, kept in zip(rows, mask, strict=True) if kept])
    summary["bad_change"] = risk_difference(summary["only_distance"], summary["only_raw"])
    return summary


def analyze(rows):
    calls = np.array([r["prediction"] for r in rows])
    errors = calls != np.array([r["label"] for r in rows])
    dates = [r["date"] for r in rows]
    results = []
    for stratified in (True, False):
        for pct in COVERAGE:
            selections = {name: keep(rows, name, pct, stratified) for name in RULES}
            for name, mask in selections.items():
                results.append(dict(matched_by_call=stratified, coverage=pct, score=name,
                                    images=int(mask.sum()), cloudy_calls=int(calls[mask].sum()),
                                    misses=int(sum(mask & errors & ~calls)),
                                    false_cloud=int(sum(mask & errors & calls)),
                                    risk_pct=100*float(errors[mask].mean())))
            if stratified and pct == 50:
                candidate, raw = selections["distance"], selections["raw"]
                primary = paired_by_date((candidate & errors, candidate, raw & errors, raw), dates)
                primary.update(delta_pp=float(100*(errors[candidate].mean()-errors[raw].mean())),
                               common=int(sum(candidate & raw)),
                               errors_removed=int(sum(raw & ~candidate & errors)),
                               errors_added=int(sum(candidate & ~raw & errors)))
    return dict(images=len(rows), indiscriminate_risk_pct=float(100*errors.mean()),
                primary=primary, curve=results, chronological=forward(rows),
                input_receipt=warning.EXTERNAL_RECEIPT,
                code=sha256_file(__file__), final_test_used=False, runtime_eligible=False,
                interpretation="Frozen image calls. Primary contrast ranks by absolute distance from half "
                "minus raw margin ranking within each predicted class at 50% coverage. Date bootstrap "
                "holds selections fixed. No per-pixel truth or live threshold is inferred.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--khonet", type=Path, required=True)
    parser.add_argument("--lenghu", type=Path, help="Optional 645-row warning audit for transfer")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    result = analyze(collect(args.khonet))
    if args.lenghu:
        result["transport"] = transport(args.lenghu, result["chronological"]["by_method"]["distance"])
    write_json(args.out, result)
