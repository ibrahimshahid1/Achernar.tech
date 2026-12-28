"""Build the offline, post-review value calculator for the public priority cohort.

Keep this page separate from the blind review packet. It contains predictions.
Each row retains the episode and seed weights of its pre-declared comparison.
A candidate draft never changes which reports would have been issued.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil

from ml.eval import coc_camera_bounds as bounds, coc_campaign as campaign
from ml.eval.coc_campaign import digest, load_json, require

ASSETS = Path(__file__).with_name("coc_score_assets")


def admitted(data, field, arm, expected):
    require(data["dev_only"] is True and data["runtime_eligible"] is False
            and data["final_test_used"] is False, "Expected public development data")
    rows = [r for r in data["rows"] if arm in r[field] and sum(r["counts"][:2])]
    result = bounds.interval_summary(rows)
    require(result and all(result[k] == expected[k] for k in ("images", "episodes", "cases", "free", "detail")),
            "Changed release policy")
    return rows, result


def target(rows, summary, selected):
    scale = bounds.weights(rows)
    detail = {v["name"]: v for v in summary["detail"]}
    grouped = defaultdict(list)
    for row in rows:
        if row["name"] in selected:
            grouped[row["name"]].append(row)
    parts = {}
    for name, group in grouped.items():
        row = group[0]
        models = [[*r["camera"], scale[r["group"], r["seed"]]] for r in group]
        item = selected[name]
        support = row["support"]
        require(support-sum(row["counts"]) == item["open"]+item["held"] and sum(row["counts"][:2]) > 0,
                "Camera support changed")
        pieces = detail[name]
        parts[item["id"]] = dict(counts=row["counts"], support=support, predictions=models,
                                 before=pieces["free"], gain=pieces["gain"])
    return dict(free=summary["free"], images=summary["images"], cases=summary["cases"],
                episodes=summary["episodes"], parts=parts)


def update(study, counts):
    lo, hi = study["free"]
    for k, part in study["parts"].items():
        if k not in counts:
            continue
        added = counts[k]
        new = [x+y for x, y in zip(part["counts"], added, strict=True)]
        preds = [r[:3] for r in part["predictions"]]
        weights = [r[-1] for r in part["predictions"]]
        a, b = bounds.identify(new, part["support"], preds, weights)["free"]
        lo += a-part["before"][0]
        hi += b-part["before"][1]
    require(study["free"][0]-1.e-9 <= lo <= hi+1.e-9 <= study["free"][1]+2.e-9, "Non-nested range")
    return [lo, hi]


def build(runs, packet, priority, joint, warnings, out):
    items, ordered = campaign.queue(packet, priority, 50)
    lookup = {r["id"]: r for r in items.values()}
    selected = {r["name"]: lookup[r["public_id"]] for r in ordered[:len(items)]}
    for item in selected.values():
        campaign.source(packet, item)
    inputs = dict(joint=digest(joint.read_bytes()), warnings=digest(warnings.read_bytes()),
                  original=digest((runs / "camera-bounds.json").read_bytes()),
                  order=campaign.ORDER, revision=campaign.REVISION)
    old, new = map(lambda path: load_json(path.read_bytes()), (joint, warnings))
    require(old["inputs"]["replay"] == new["inputs"]["replay.json"] and
            old["inputs"]["screen"] == new["inputs"]["texture.json"], "Different development inputs")
    require(old["rows"] == [dict((k, v) for k, v in row.items() if k != "admit") for row in new["rows"]],
            "Different public rosters or predictions")
    studies = {
        "original": target(*campaign.cohort(runs), selected),
        "guarded": target(*admitted(old, "kept", "repeat_veto", old["mae_change"]["repeat_veto"]), selected),
        "warnings": target(*admitted(new, "admit", "screen", new["comparison"]), selected),
    }
    ids = {item["id"]: dict(rank=i+1, key=item["key"], open=item["open"], allowed=item["allowed"])
           for i, item in enumerate(selected.values())}
    drafts, checksums = {}, {}
    for key in ("screened", "consensus", "majority", "initial"):
        blob = (packet / "drafts" / (key+".json")).read_bytes()
        checksums[key] = digest(blob)
        drafts[key] = campaign.verify(load_json(blob), items)
    check = {key: {name: update(study, counts) for name, study in studies.items()}
             for key, counts in drafts.items()}
    payload = dict(header=campaign.empty(), ids=ids, studies=studies, presets=drafts)
    out.mkdir(parents=True, exist_ok=False)
    for name in ("index.html", "score.js"):
        shutil.copyfile(ASSETS / name, out / name)
    shutil.copyfile(ASSETS.parent / "coc_review_assets" / "draft.js", out / "draft.js")
    (out / "study.js").write_text("const STUDY=" + json.dumps(payload, separators=(",", ":"),
                                                            allow_nan=False) + ";\n")
    campaign.save(out / "verification.json", dict(
        reader=digest(Path(__file__).read_bytes()), inputs=inputs, drafts=checksums, expected=check,
        dev_only=True, training_approved=False, runtime_eligible=False,
        files={p.name: digest(p.read_bytes()) for p in out.iterdir()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runs", "packet", "priority", "joint", "warnings", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    build(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
