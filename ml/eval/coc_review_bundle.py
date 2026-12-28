"""Package a local-only adjudication queue after two frozen public review passes.

Run prepare before assigning the second group. Audit against observed labels
only after both passes are frozen. A conservative manual-copy option withholds
proposals when the independent passes or available producer checks conflict.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import io
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

from ml.eval import coc_campaign as campaign
from ml.eval.coc_campaign import digest, load_json, require
from ml.eval.coc_history import MANIFEST_SHA


ASSETS = Path(__file__).with_name("coc_review_assets")


def link(current, pair, jpg):
    """Verify the anonymous context frame against the pinned E7 history."""
    def date(x):
        return datetime.strptime(x, "%Y-%m-%d-%H-%M-%S")
    require(pair and pair["mask_id"] and digest(jpg) == pair["sha256"],
            "Missing or changed prior image")
    t, prior = date(current), date(pair["previous_id"])
    age = (t-prior).total_seconds()
    require(0 < age <= 1500 and age == pair["seconds"] and t.date() == prior.date(),
            "Expected same-episode ordered exposures")
    with Image.open(io.BytesIO(jpg)) as im:
        require(im.format == "JPEG" and im.size == (512, 512), "Invalid prior camera frame")
        im.verify()
    return int(age)


def context(history, items, ordered, where, *, prepare=False):
    blob = (history / "manifest.json").read_bytes()
    require(digest(blob) == MANIFEST_SHA, "Unverified prior-image manifest")
    past = load_json(blob)
    codes = {item["id"]: number for number, item in items.items()}
    names = {codes[r["public_id"]]: r["name"] for r in ordered[:len(items)]}
    directory = where / "previous"
    if prepare:
        directory.mkdir()
    ages, receipt = {}, {}
    for code, name in names.items():
        pair = past.get(name)
        require(pair is not None, "Unavailable history. Never substitute another night.")
        path = directory / (code + ".jpg")
        if prepare:
            data = (history / "images" / (pair["previous_id"] + ".jpg")).read_bytes()
            link(name, pair, data)
            path.write_bytes(data)
        data = path.read_bytes()
        sec = link(name, pair, data)
        same_day = [k for k, v in names.items() if k != code and v[:10] == name[:10]]
        ages[code] = dict(previous_seconds_ago=sec, same_day=same_day)
        receipt[code] = dict(prior_sha256=pair["sha256"], seconds=sec, mask=pair["mask_id"],
                             current_sha256=items[code]["sha256"])
    path = where / "context.json"
    if prepare:
        campaign.save(path, ages)
    supplied = load_json(path.read_bytes())
    require(supplied.keys() == ages.keys(), "Incomplete time context")
    for code, expected in ages.items():
        found = supplied[code]
        require(found["previous_seconds_ago"] == expected["previous_seconds_ago"]
                and sorted(found["same_day"]) == sorted(expected["same_day"]),
                "Unverified neighboring exposure")
    return ages, receipt


def annotations(work, items, packet, expected_audit_sha256):
    """Rebuild masks from the frozen files, without changing the freeze."""
    dest = work / "frozen"
    blob = (dest / "freeze.json").read_bytes()
    frozen = load_json(blob)
    audit_bytes = (work / "results.json").read_bytes()
    require(digest(audit_bytes) == expected_audit_sha256, "Audit differs from independently recorded digest")
    audit = load_json(audit_bytes)
    hashes, drafts, panels = campaign.proposals(items, packet, work)
    require(frozen["readers"] == hashes and frozen["images"] == len(items)
            and frozen["revision"] == audit["revision"] == campaign.REVISION
            and frozen["source"] == digest(Path(campaign.__file__).read_bytes())
            and frozen["priority_sha256"] == campaign.ORDER
            and audit["freeze"] == digest(blob) and audit["draft"] is True and audit["dev_only"] is True
            and audit["training_approved"] is False and audit["runtime_eligible"] is False,
            "Campaign not frozen or mismatch with audit")
    for k, draft in drafts.items():
        raw = (dest / (k + ".json")).read_bytes()
        require(digest(raw) == frozen["exports"][k] and load_json(raw) == draft,
                "Review export changed")
    return audit, panels, dict(freeze=digest(blob), results=digest(audit_bytes),
                               protocol=digest((work / "protocol.txt").read_bytes()))


def screened(first, second, checks):
    """Require two confident agreements plus same-class producer overlap.

    This is a veto on a convenience feature, never a validation estimate.
    No expert label is inferred from agreement or lack of disagreement.
    """
    take = first == second
    for cm in checks:
        matrix = np.asarray(cm)
        require(matrix.shape == (3, 4) and np.issubdtype(matrix.dtype, np.integer)
                and (matrix >= 0).all(), "Invalid published-label check")
        known = matrix[:, :3]
        if known.sum() != np.trace(known):
            return np.full_like(first, campaign.UNKNOWN)
        take &= np.isin(first, np.flatnonzero(np.diag(known)))
    return np.where(take, first, campaign.UNKNOWN).astype(np.uint8)


def overlap_conflicts(checks):
    return sum(sum(line[j] for j in range(3) if i != j)
               for check in checks for i, line in enumerate(check))


def build(work, history, items, ordered, packet, out, initial_audit_sha256, temporal_audit_sha256):
    paired = work / "temporal"
    ages, receipt = context(history, items, ordered, paired)
    one, a, stamp_a = annotations(work, items, packet, initial_audit_sha256)
    two, b, stamp_b = annotations(paired, items, packet, temporal_audit_sha256)
    require(one["original"] == two["original"] and len(two["queue"]) == len(items)
            and [e["id"] for e in two["queue"]] == [r["public_id"] for r in ordered[:len(items)]],
            "Different studies or priority queues")
    notes = [load_json((paired / r / "proposals.json").read_bytes()) for r in campaign.READERS]
    anon = {item["id"]: n for n, item in items.items()}
    info, screened_draft = {}, campaign.empty()
    for row in two["queue"]:
        key = row["id"]
        number = anon[key]
        item = items[number]
        allowed = campaign.allowed_mask(item)
        require(row["eligible"] == item["open"], "Mismatched eligible area")
        checks = [run["check"]["per_image"][key]["consensus"]["confusion"] for run in (one, two)]
        offered = screened(a[key]["consensus"], b[key]["consensus"], checks)
        draft = campaign.encode(offered, allowed)
        if draft:
            screened_draft["items"].append(dict(id=key, key=item["key"], runs=draft))
        layers = {k: campaign.encode(b[key][k], allowed)
                  for k in ("consensus", "majority", "unanimous")}
        layers.update(initial=campaign.encode(a[key]["majority"], allowed), screened=draft)
        conflict = overlap_conflicts(checks)
        require(sum(n for _, n, _ in layers["majority"]) == row["eligible"], "Incomplete voting")
        info[key] = dict(**layers, notes=[note[number]["note"] for note in notes],
                         age=ages[number]["previous_seconds_ago"], rank=row["rank"],
                         related=[items[k]["id"] for k in ages[number]["same_day"]],
                         open=item["open"], sure=item["open"]-row["unresolved"],
                         usable=sum(n for _, n, _ in draft), conflicts=conflict,
                         disagree=row["disagree"], remaining=row["remaining"])
    campaign.verify(screened_draft, items)
    out.mkdir(parents=True, exist_ok=False)
    for name in ("source", "prior", "drafts"):
        (out / name).mkdir()
    for number, item in items.items():
        key = item["id"]
        shutil.copyfile(packet / "source" / (key+".png"), out / "source" / (key+".png"))
        shutil.copyfile(paired / "previous" / (number+".jpg"), out / "prior" / (key+".jpg"))
    for f in ASSETS.iterdir():
        if f.suffix in {".html", ".js", ".css"}:
            shutil.copyfile(f, out / f.name)
    for src, name in ((paired, "consensus"), (paired, "majority"), (work, "initial")):
        layer = "majority" if name == "initial" else name
        shutil.copyfile(src / "frozen" / (layer+".json"), out / "drafts" / (name+".json"))
    campaign.save(out / "drafts/screened.json", screened_draft)
    # Keep the complete revision for import compatibility. Only 50 assets ship.
    shutil.copyfile(packet / "packet.js", out / "packet.js")
    def stats(run, mode):
        result = run["scenarios"][mode]
        check = run["check"]["overall"][mode]
        return dict(free=result["free"], pixels=result["pixels"], reduction=result["reduction"],
                    coverage=check["coverage"], accuracy=check["accuracy"],
                    recall=check["class_recall"][2], images=result["reviewed"])
    summary = dict(original=two["original"], majority=stats(two, "majority"),
                   consensus=stats(two, "consensus"), initial=stats(one, "majority"),
                   open=sum(x["open"] for x in info.values()), total=len(ordered),
                   ties=sum(x["three_way"] for x in two["queue"]))
    payload = json.dumps([summary, info], allow_nan=False, separators=(",", ":"))
    (out / "data.js").write_text("const [SUMMARY,DETAILS]="+payload+";\n")
    campaign.save(out / "provenance.json", dict(
        revision=campaign.REVISION, order=campaign.ORDER, dev_only=True, draft=True,
        training_approved=False, runtime_eligible=False, first=stamp_a, paired=stamp_b,
        manifest=MANIFEST_SHA, inputs=receipt,
        context=digest((paired / "context.json").read_bytes()),
        builder=digest(Path(__file__).read_bytes()),
        files={str(p.relative_to(out)): digest(p.read_bytes())
               for p in sorted(out.rglob("*")) if p.is_file()}))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "build"))
    for option in ("packet", "work", "priority", "history"):
        cli.add_argument("--"+option, type=Path, required=True)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--initial-audit-sha256", help="Initial audit digest recorded when the audit was issued")
    cli.add_argument("--temporal-audit-sha256", help="Paired audit digest recorded when the audit was issued")
    cli.add_argument("--count", type=int, default=50)
    args = cli.parse_args()
    items, ordered = campaign.queue(args.packet, args.priority, args.count)
    if args.action == "prepare":
        where = args.work / "temporal"
        where.mkdir()
        campaign.prepare(args.packet, items, where / "raw")
        context(args.history, items, ordered, where, prepare=True)
        shutil.copyfile(ASSETS / "protocol.txt", where / "protocol.txt")
    else:
        if not args.out or not args.initial_audit_sha256 or not args.temporal_audit_sha256:
            cli.error("Build requires --out and the independently recorded digests for both audits")
        build(args.work, args.history, items, ordered, args.packet, args.out,
              args.initial_audit_sha256, args.temporal_audit_sha256)


if __name__ == "__main__":
    main()
