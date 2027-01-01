"""Audit slope-only probability calibration with raw-margin warnings preserved."""

from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path

from ml.data_pipeline.public_common import sha256_file, write_json, write_jsonl
from ml.eval import coc_calibration_replay as replay, coc_calibration_summary as calibration
from ml.eval import coc_cold_start as cold, coc_noage_score as score
from ml.eval import coc_repeatability as repeat
from ml.train import coc_folds as folds


DEVELOPMENT_SUMMARY = "8a545b4527f2c5566b6074a607dfa1dd09175ca695eea7f9342c3f3bdb595660"
EXTERNAL_RECEIPT = "90cc1c94acce8b110517c45e1290b18caa9c332fbad8ef7ea18f31ecbd60e228"
POLICIES = ("weighted_current", "bounded", "temperature", "temperature_preserve_veto")


def warned(low, visible):
    if not 0 <= low <= visible or visible <= 0:
        raise ValueError("Invalid low-margin or visible count")
    return 4 * low > visible


def margin_states(bounded, temperature):
    """Record warning states at the original threshold for every seed."""
    if not bounded or not temperature:
        if bounded is not None or temperature is not None:
            raise ValueError("Calibration changed support availability")
        return None
    if any(bounded[k] != temperature[k] for k in ("cloud", "visible", "blocked", "support", "different")):
        raise ValueError("Calibration changed hard prediction or reporting support")
    return dict(visible=bounded["visible"], cloud=bounded["cloud"],
                bounded_low=bounded["uncertain"], temperature_low=temperature["uncertain"],
                bounded_warning=warned(bounded["uncertain"], bounded["visible"]),
                temperature_warning=warned(temperature["uncertain"], temperature["visible"]),
                bounded_sensitivity=bounded["sensitivity"], temperature_sensitivity=temperature["sensitivity"])


def allowed_with_raw_veto(calibrated_report, states):
    """Continue to require all three calibrated approvals and keep every raw margin veto."""
    if calibrated_report is None:
        return None
    if len(states) != 3 or any(v is None for v in states):
        raise ValueError("Approved estimate has incomplete margin evidence")
    return calibrated_report if not any(v["bounded_warning"] for v in states) else None


def development(registered, screen, prior, study):
    summary_path = study / "calibration.json"
    frozen = score.read(summary_path, DEVELOPMENT_SUMMARY)
    originals = score.index(score.read(registered, cold.REPLAY_SHA)["frames"])
    trust = score.read(screen, cold.SCREEN_SHA)
    specs = {(r["seed"], r["fold"]): r for r in trust["fits"]}
    rows = score.read(prior / "reviewed/combined.json", replay.COMBINED)["rows"]
    members, receipts = calibration.read_members(study / "replay", study / "fits")
    if {int(k): v for k, v in frozen["receipts"].items()} != receipts or members.keys() != originals.keys():
        raise ValueError("Changed IBR-127 development inputs")
    if len(rows) != 645 or len({r["name"] for r in rows}) != len(rows):
        raise ValueError("Changed development roster")
    evidence = []
    for row in rows:
        calibration.join(row, members, originals, trust["features"], specs)
        states = [margin_states(m["arms"]["bounded"]["routed"], m["arms"]["temperature"]["routed"])
                  for m in row["members"]]
        if row["original_history"] == "paired" and any(v["bounded_low"] != v["temperature_low"] for v in states):
            raise ValueError("Paired route changed its margin")
        reports = row["reports"]
        reports["temperature_preserve_veto"] = allowed_with_raw_veto(reports["temperature"], states)
        if reports["temperature_preserve_veto"] != reports["bounded"]:
            raise ValueError("The veto-preserving arm did not reproduce bounded reports")
        outcomes = {arm: repeat.truth_bounds(row["counts"], row["support"], reports[arm])
                    if reports[arm] is not None else "withheld" for arm in POLICIES}
        evidence.append(dict(
            name=row["name"], episode=row["episode"], fold=row["fold"], route=row["original_history"],
            counts=row["counts"], support=row["support"], gate=row["gate"], seed_margins=dict(zip(folds.SEEDS, states)),
            reports={a: ratio(reports[a]) for a in POLICIES}, truth_outcomes=outcomes,
            vetoes={a: row["vetoes"][a] for a in ("weighted_current", "bounded", "temperature")},
        ))
    reporting = {a: score.policy(rows, a, "bounded") for a in POLICIES}
    for arm in POLICIES[:-1]:
        if reporting[arm]["issued"] != frozen["reporting"][arm]["issued"]:
            raise ValueError("Frozen reporting count changed")
    added = [r for r in evidence if r["reports"]["temperature"] is not None and r["reports"]["bounded"] is None]
    by_raw_warnings = []
    for n in range(4):
        cohort = [r for r in added if sum(v["bounded_warning"] for v in r["seed_margins"].values()) == n]
        by_raw_warnings.append(dict(raw_warning_seeds=n, images=len(cohort),
                                    episodes=len({r["episode"] for r in cohort}),
                                    truth=dict(Counter(r["truth_outcomes"]["temperature"] for r in cohort))))
    if by_raw_warnings[0]["images"]:
        raise ValueError("A temperature-only addition lacks a raw margin warning")
    return evidence, dict(
        images=len(evidence), reporting=reporting, temperature_only_by_raw_warning_seeds=by_raw_warnings,
        temperature_only_by_fold=dict(Counter(r["fold"] for r in added)),
        temperature_only_episodes=len({r["episode"] for r in added}),
        temperature_only_reference_gate=dict(Counter(r["gate"] for r in added)),
        reliability=frozen["reliability"]["equal_episode"],
        reliability_changes=frozen["reliability"]["equal_episode_changes"],
        receipts=receipts,
    )


def ratio(value):
    return [value.numerator, value.denominator] if isinstance(value, Fraction) else None


def external_rows(folder, receipt):
    by_seed = {}
    for seed in folds.SEEDS:
        path = folder / f"{seed}.jsonl"
        if sha256_file(path) != receipt["seeds"][str(seed)]["counts"]:
            raise ValueError("Changed KHOnet counts")
        with path.open() as stream:
            rows = list(map(json.loads, stream))
        by_seed[seed] = {r["id"]: r for r in rows}
        if len(by_seed[seed]) != len(rows) or len(rows) != receipt["images"]:
            raise ValueError("Changed KHOnet roster")
    anchor = by_seed[folds.SEEDS[0]]
    if any(v.keys() != anchor.keys() for v in by_seed.values()):
        raise ValueError("Different external cohorts by seed")
    for name in sorted(anchor):
        members = [by_seed[seed][name] for seed in folds.SEEDS]
        label = anchor[name]["label"]
        if label not in {"ClearNoAurora", "CloudyNoAurora"} or any(r["label"] != label for r in members):
            raise ValueError("Changed KHOnet label")
        if any(r["cloud"]["bounded"] != r["cloud"]["temperature"] for r in members):
            raise ValueError("Temperature changed a hard pixel count")
        values = [r["visible"] for r in members]
        cloud = [r["cloud"]["bounded"] for r in members]
        if any(not 0 <= c <= v for c, v in zip(cloud, values, strict=True)):
            raise ValueError("Invalid KHOnet cloud count")
        raw = [warned(r["low"]["bounded"], r["visible"]) for r in members]
        temp = [warned(r["low"]["temperature"], r["visible"]) for r in members]
        retained = [b or t for b, t in zip(raw, temp, strict=True)]
        flag = {k: sum(bits) >= 2 for k, bits in
                (("bounded", raw), ("temperature", temp), ("temperature_preserve_warning", retained))}
        if flag["bounded"] and not flag["temperature_preserve_warning"]:
            raise ValueError("A bounded warning was erased")
        yield dict(name=name, label=label, cloudy=sum(2 * c > v for c, v in zip(cloud, values, strict=True)) >= 2,
                   warning=flag, bounded_warning_votes=sum(raw), temperature_warning_votes=sum(temp))


def external(folder):
    receipt = score.read(folder / "receipt.json", EXTERNAL_RECEIPT)
    rows = list(external_rows(folder, receipt))
    classes = Counter(r["label"] for r in rows)
    if classes != {"ClearNoAurora": 3698, "CloudyNoAurora": 9827}:
        raise ValueError("Wrong KHOnet class totals")
    warnings = {}
    for arm in rows[0]["warning"]:
        counts = {False: Counter(), True: Counter()}
        for r in rows:
            group = counts[r["warning"][arm]]
            group["images"] += 1
            expected = r["label"] == "CloudyNoAurora"
            group["cloud_miss"] += expected and not r["cloudy"]
            group["false_cloud"] += not expected and r["cloudy"]
        warnings[arm] = dict(warned=dict(counts[True]), unwarned=dict(counts[False]))
    erased = [r for r in rows if r["warning"]["bounded"] and not r["warning"]["temperature"]]
    erased_status = dict(
        images=len(erased), cloud_misses=sum(r["label"] == "CloudyNoAurora" and not r["cloudy"] for r in erased),
        false_cloud=sum(r["label"] == "ClearNoAurora" and r["cloudy"] for r in erased),
    )
    return rows, dict(images=len(rows), classes=dict(classes), warnings=warnings,
                      temperature_erased=erased_status, receipt=EXTERNAL_RECEIPT)


def run(registered, screen, prior, study, khonet, out):
    dev_rows, dev = development(registered, screen, prior, study)
    kho_rows, kho = external(khonet)
    out.mkdir()
    exposure, transfer = out / "lenghu.jsonl", out / "khonet.jsonl"
    write_jsonl(exposure, dev_rows)
    write_jsonl(transfer, kho_rows)
    write_json(out / "summary.json", dict(
        development=dev, external=kho,
        scope=dict(development_only=True, final_test_used=False, runtime_eligible=False, refit=False),
        rules=dict(development="All three original approvals. Preserved-veto arm also requires every "
                              "raw bounded margin to pass. Temperature-only approvals can be tagged for review.",
                   external="Per-seed warning when more than 25% of visible pixels have absolute "
                            "log-odds below ln(3). Retain the union per seed, then require at least two of "
                            "three warnings. KHOnet image classes diagnose transfer errors.",
                   truth="Good and bad require proof under all feasible completions of the registered "
                         "human counts, with more than 30% obstruction or 25 pp cloud error defining bad."),
        evidence={p.name: sha256_file(p) for p in (exposure, transfer)}, code=sha256_file(__file__),
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("registered", "screen", "prior", "study", "khonet", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
