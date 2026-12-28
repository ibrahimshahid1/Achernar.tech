"""Audit sealed, non-human sky proposals against concealed public development pixels.

Never present model outcomes to readers. The baseline and reporting rule
comparisons keep their original rosters, episode weights and all seeds.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

from ml.eval import (
    coc_anchored_inputs as source,
    coc_area_bounds as area,
    coc_campaign as c,
    coc_repeatability as repeat,
    coc_review_robustness as robust,
    coc_review_score as score,
    coc_swarm as swarm,
)

SCORECARD = "0cfe0fdfcb5f9f2f387319c6ce69f2ba4f87b6b4f843ffa857557ec226e3f275"
PERCENTAGES = (0, 1, 5, 10, 20, 25, 50, 100)


def counts(mask, layer):
    return np.bincount(layer[mask & (layer < 3)], minlength=3).tolist()


def score_table(table):
    """Include macro episode accuracy, zero coverage and conditional denominators."""
    by_episode = defaultdict(lambda: np.zeros((3, 4), np.int64))
    for episode, cm in table:
        by_episode[episode] += np.array(cm)
    summary = c.scores(sum(by_episode.values(), np.zeros((3, 4), np.int64)))
    accuracy = [q for m in by_episode.values() if (q := c.scores(m)["accuracy"]) is not None]
    image_accuracy = [q for _, m in table if (q := c.scores(np.asarray(m))["accuracy"]) is not None]
    summary.update(episodes=len(by_episode), scored_episodes=len(accuracy),
                   mean_episode_accuracy=float(np.mean(accuracy)) if accuracy else None,
                   images=len(table), scored_images=len(image_accuracy),
                   below_half=sum(v < .5 for v in image_accuracy))
    return summary


def spatial(records):
    pilot = {r["episode"] for r in records.values() if r["rank"] <= 50}
    groups = dict(all=list(records.values()),
                  pilot=[r for r in records.values() if r["rank"] <= 50],
                  additional=[r for r in records.values() if r["rank"] > 50],
                  other_episodes=[r for r in records.values() if r["episode"] not in pilot])
    return {
        key: dict(
            images=len(rows), episodes=len({r["episode"] for r in rows}),
            eligible=sum(r["eligible"] for r in rows),
            contested=sum(r["contested"] for r in rows),
            changed=sum(r["changed"] for r in rows),
            proposals={s: sum(sum(r["proposals"][s]) for r in rows) for s in swarm.SCENARIOS},
            hidden={s: score_table([(r["episode"], r["hidden"][s]) for r in rows]) for s in swarm.SCENARIOS},
        )
        for key, rows in groups.items() if rows
    }


def rasterize(audit, history, packet, reviews, output):
    """Freeze open-only suggestions. No truth enters the decision function."""
    archive = swarm.journal(packet)["archive"]
    items, ordered = c.queue(audit / "viewer", audit / "priority.csv", 248)
    selected = {n: item for n, item in items.items() if n in reviews}
    records = {}
    drafts = {key: c.empty() for key in swarm.SCENARIOS}
    for n, item, row, image, prior, seconds, truth, active, allowed, hidden, fit in source.references(audit, history):
        if n not in reviews:
            continue
        m = archive[n]
        ident, episode = item["id"], row["episode"]
        c.require(m["key"] == item["key"] and m["id"] == ident and m["rank"] == int(row["rank"])
                  and m["episode"] == episode and m["current"] == c.digest(image)
                  and m["previous"] == c.digest(prior) and m["seconds"] == seconds
                  and m["truth"] == c.digest(truth.tobytes()) and m["geometry"] == c.digest(active.tobytes())
                  and m["eligible"] == int(allowed.sum()) and m["test"] == int((hidden & (truth < 3)).sum())
                  and m["exposed"] == int((fit & (truth < 3)).sum()), "Changed public reference")
        layers = swarm.layers(reviews[n])
        a, b, third = [layers[k] for k in swarm.READERS]
        records[ident] = dict(
            number=n, rank=m["rank"], episode=episode, seconds=seconds, support=int(active.sum()),
            locked=item["held"], eligible=m["eligible"], original=counts(active, truth),
            contested=int(np.sum(allowed & ((a != b) | (b != third)))),
            changed=int(np.sum(allowed & (layers["complete"] != layers["majority"]))),
            proposals={key: counts(allowed, layer) for key, layer in layers.items()},
            hidden={key: c.agreement(truth, layer, hidden).tolist() for key, layer in layers.items()},
        )
        for key, layer in layers.items():
            runs = c.encode(layer, allowed)
            if runs:
                drafts[key]["items"].append(dict(id=ident, key=item["key"], runs=runs))
    c.require(len(selected) == len(records) == len(reviews), "Incomplete imagery")
    (output / "drafts").mkdir()
    additions, receipts = {}, {}
    for key, draft in drafts.items():
        path = output / "drafts" / f"{key}.json"
        c.save(path, draft)
        blob = path.read_bytes()
        receipts[key] = c.digest(blob)
        added = c.verify(c.load_json(blob), selected)
        c.require(added == {k: v["proposals"][key] for k, v in records.items() if sum(v["proposals"][key])},
                  "Incorrect draft encoding")
        if key not in ("supported", "strict", "unanimous"):
            c.require(all(sum(added[k]) == v["eligible"] for k, v in records.items()), "Incomplete draft")
        additions[key] = added
    return items, ordered, records, additions, receipts


def policies(runs, policy, items, ordered):
    receipt = swarm.checked(policy / "score" / "verification.json", SCORECARD)
    inputs = c.load_json(receipt)["inputs"]
    c.require(inputs["order"] == c.ORDER and inputs["revision"] == c.REVISION, "Wrong review cohort")
    swarm.checked(runs / "camera-bounds.json", inputs["original"])
    old = c.load_json(swarm.checked(policy / "joint.json", inputs["joint"]))
    recent = c.load_json(swarm.checked(policy / "veto.json", inputs["warnings"]))
    c.require(old["rows"] == [{k: v for k, v in r.items() if k != "admit"} for r in recent["rows"]],
              "Cannot compare changed policies")
    lookup = {r["id"]: r for r in items.values()}
    selected = {r["name"]: lookup[r["public_id"]] for r in ordered}
    rows, base = c.cohort(runs)
    studies = dict(
        original=score.target(rows, base, selected),
        guarded=score.target(*score.admitted(old, "kept", "repeat_veto", old["mae_change"]["repeat_veto"]),
                             selected),
        warnings=score.target(*score.admitted(recent, "admit", "screen", recent["comparison"]), selected))
    c.require(all(abs(studies["original"]["parts"][r["public_id"]]["gain"] - float(r["width_removed"])) < 1.e-9
                  for r in ordered), "Expected unchanged weights")
    return studies, recent["rows"], rows, base


def report_risk(rows, added_by_name):
    """Keep the eligibility decisions fixed. Only adjudicate their possible errors."""
    by_name = defaultdict(list)
    for r in rows:
        by_name[r["name"]].append(r)
    outcomes = defaultdict(Counter)
    gates = Counter()
    high_missed = 0
    for name, trio in by_name.items():
        r = trio[0]
        c.require(len(trio) == 3 and all(t["counts"] == r["counts"] and t["support"] == r["support"]
                                        for t in trio), "Inconsistent camera inputs")
        if r["counts"] is None:
            c.require(name not in added_by_name and not any(t["kept"] or t["admit"] for t in trio),
                      "Missing camera support")
            gates["missing"] += 1
            continue
        extra = added_by_name.get(name, [0, 0, 0])
        current = [a+b for a, b in zip(r["counts"], extra, strict=True)]
        gate = area.bounds(current, r["support"])["gate"]
        gates[gate] += 1
        if gate == "high" and all(t["camera"][2] * 16 * 10 >= 7 * t["support"] for t in trio):
            high_missed += 1
        for t in trio:
            for key, field, arm in (("guarded", "kept", "repeat_veto"), ("warnings", "admit", "screen")):
                if arm in t[field]:
                    ratio = Fraction(*t["camera"][1:])
                    outcomes[key][repeat.truth_bounds(current, t["support"], ratio)] += 1
        ratio = repeat.combine(trio, 3, 100)
        if ratio is not None:
            outcomes["median"][repeat.truth_bounds(current, r["support"], ratio)] += 1
    return dict(gates=dict(gates), missed_by_all=high_missed,
                outcomes={k: dict(issued=sum(v.values()), good=v["good"], bad=v["bad"], unknown=v["unknown"])
                          for k, v in outcomes.items()})


def sensitivity(study, additions, groups, stress):
    free = study["free"]
    checked = score.update(study, additions)
    curve = {}
    for percent in (PERCENTAGES if stress else (0,)):
        if percent == 100:
            # A free reassignment restores exactly the initial feasible set.
            pair = list(free)
        else:
            pair, effects = robust.summarize(study, additions, groups, percent)
        if percent == 0:
            c.require(np.allclose(checked, pair, atol=1.e-9, rtol=0), "Inconsistent clean comparison")
            episodes = {str(k): robust.drop_groups(pair, effects, k) for k in (1, 2, 5, 10)}
        else:
            c.require(pair[0] <= previous[0]+1.e-9 and pair[1] >= previous[1]-1.e-9, "Non-nested estimates")
        previous = curve[str(percent)] = pair
    width = checked[1] - checked[0]
    return dict(free=checked, width=width, reduction=1-width/(free[1]-free[0]) if free[1] > free[0] else None,
                max_percent_per_image=curve, failed_episodes=episodes)


def expand(pilot, spatial_checks, remaining):
    """The pilot tests whether the additional development review is worthwhile."""
    full = pilot["complete"]
    intervals = (full["free"], full["max_percent_per_image"]["5"], full["failed_episodes"]["1"])
    unresolved = any(lo <= 0 <= hi for lo, hi in intervals)
    useful = ((spatial_checks["majority"]["accuracy"] or 0) > .50
              or (spatial_checks["supported"]["accuracy"] or 0) > .70)
    return dict(unstable=unresolved, remaining_pp=remaining, informative=useful,
                expand=unresolved and remaining > 1 and useful)


def run(audit, history, packet, sealed, sha256, runs, policy, output):
    reviews = swarm.reopen(packet, sealed, sha256)
    output.mkdir(exist_ok=False)
    items, ordered, records, added, drafts = rasterize(audit, history, packet, reviews, output)
    checks = spatial(records)
    studies, routed, rows, base = policies(runs, policy, items, ordered)
    names = {r["public_id"]: r["name"] for r in ordered}
    groups = {k: v["episode"] for k, v in records.items()}
    for ident, entry in records.items():
        source_part = studies["original"]["parts"][ident]
        c.require(source_part["counts"] == entry["original"] and source_part["support"] == entry["support"],
                  "Changed camera count or support")
    comparisons = {}
    for rule, study in studies.items():
        results = {}
        for key, additions in added.items():
            results[key] = sensitivity(study, additions, groups,
                                       key in ("supported", "complete", "strict", "majority"))
        comparisons[rule] = dict(original={k: v for k, v in study.items() if k != "parts"}, results=results)
    original = comparisons["original"]["results"]
    for key in ("supported", "complete"):
        repeat_result = c.evaluate(rows, base, added[key], ordered)
        c.require(np.allclose(repeat_result["free"], original[key]["free"], atol=1.e-9, rtol=0),
                  "Aggregate comparison changed")
        for ident, data in records.items():
            data.setdefault("impact", {})[key] = repeat_result["effects"][ident]
    risk = {key: report_risk(routed, {names[ident]: value for ident, value in proposals.items()})
            for key, proposals in {"publisher": {}, **added}.items()}
    widths = [float(r["width_removed"]) for r in ordered]
    decision = expand(original, checks["pilot"]["hidden"], sum(widths[50:])) if len(reviews) == 50 else None
    source_files = {m.__name__: c.digest(Path(m.__file__).read_bytes())
                    for m in (swarm, c, robust, score, source, repeat, area)}
    summary = dict(**swarm.FLAGS, schema="public-sky-checks-v1",
                   reader=c.digest(Path(__file__).read_bytes()), code=source_files, sealed=sha256,
                   inputs=swarm.INPUTS, rules=swarm.RULES, scorecard=SCORECARD, drafts=drafts,
                   spatial=checks, comparisons=comparisons, risk=risk, decision=decision,
                   remaining=robust.planning(original["complete"]["free"], widths[len(reviews):]))
    c.save(output / "records.json", records)
    c.save(output / "summary.json", dict(summary, records=c.digest((output / "records.json").read_bytes())))
    print(c.digest((output / "summary.json").read_bytes()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("audit", "history", "packet", "sealed", "runs", "policy", "output"):
        cli.add_argument("--"+arg, type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    run(**vars(cli.parse_args()))
