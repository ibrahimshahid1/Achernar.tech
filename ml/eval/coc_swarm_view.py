"""Build a read-only offline atlas of the frozen public development review.

This is post-review analysis. Never mix these files with reader assignments.
No model, operator export or private photograph is needed by the browser.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
from PIL import Image

from ml.eval import (
    coc_anchored_inputs as source,
    coc_campaign as c,
    coc_swarm as swarm,
    coc_swarm_recovery as recovery,
    coc_swarm_score as score,
    coc_swarm_transfer as comparison,
)

ASSETS = Path(__file__).with_name("coc_swarm_assets")


def verify_study(path, sha256):
    summary = c.load_json(swarm.checked(path / "summary.json", sha256))
    c.require(summary["schema"] == "public-sky-checks-v1" and summary["inputs"] == swarm.INPUTS
              and summary["rules"] == swarm.RULES and set(summary["drafts"]) == set(swarm.SCENARIOS)
              and all(summary[k] is v for k, v in swarm.FLAGS.items()), "Unrecognized development results")
    records = c.load_json(swarm.checked(path / "records.json", summary["records"]))
    for field, digest in summary["drafts"].items():
        swarm.checked(path / "drafts" / f"{field}.json", digest)
    return summary, records


def write_csv(output, records):
    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["rank", "id", "episode", "active", "published", "protected", "eligible",
                         "dissent", "overruled", "unanimous", "strict", "supported",
                         "clear", "cloud", "obstruction", "hidden", "hidden_matches", "hidden_supported",
                         "hidden_supported_matches", "complete_remaining_pp", "supported_remaining_pp"])
        for ident, r in sorted(records.items(), key=lambda t: t[1]["rank"]):
            guessed, hidden = r["proposals"], r["hidden"]
            total = np.asarray(hidden["complete"])
            partial = np.asarray(hidden["supported"])
            writer.writerow([r["rank"], ident, r["episode"], r["support"], sum(r["original"]),
                             r["locked"], r["eligible"], r["contested"], r["changed"],
                             sum(guessed["unanimous"]), sum(guessed["strict"]), sum(guessed["supported"]),
                             *guessed["complete"], total.sum(), np.trace(total), partial[:, :3].sum(),
                             np.trace(partial), r["impact"]["complete"]["remaining"],
                             r["impact"]["supported"]["remaining"]])


def script(path, prefix, payload, suffix):
    blob = json.dumps(payload, separators=(",", ":"), allow_nan=False, sort_keys=True)
    path.write_text(prefix + blob + suffix + "\n", encoding="utf-8")


def array_bundle(path, records, drafts):
    """Portable indexed proposals, one camera grid per priority rank.

    Never include survey masks. The value 255 means no new class, including
    already published, protected and exterior pixels. No object arrays.
    """
    names = sorted(records, key=lambda ident: records[ident]["rank"])
    c.require([records[k]["rank"] for k in names] == list(range(1, 1+len(names))), "Noncontiguous ranks")
    with ZipFile(path, "x", compression=ZIP_DEFLATED) as archive:
        def put(field, array):
            info = ZipInfo(field + ".npy")
            info.external_attr = 0o600 << 16
            info.compress_type = ZIP_DEFLATED
            with archive.open(info, "w") as stream:
                np.lib.format.write_array(stream, array, allow_pickle=False)

        put("public_id", np.asarray(names, dtype=str))
        put("rank", np.arange(1, len(names)+1, dtype=np.int32))
        put("schema", np.asarray("achernar-sky-suggestions-v1"))
        put("revision", np.asarray(c.REVISION))
        put("no_proposal", np.asarray(c.UNKNOWN, dtype=np.uint8))
        for key, value in swarm.FLAGS.items():
            put(key, np.asarray(value))
        data = np.empty((len(names), c.SIZE, c.SIZE), np.uint8)
        for key in ("complete", "supported", "strict"):
            data.fill(c.UNKNOWN)
            for plane, ident in zip(data, names, strict=True):
                flat = plane.ravel()
                end = 0
                for start, length, value in drafts[key].get(ident, []):
                    c.require(end <= start < start+length <= flat.size and value in (0, 1, 2), "Invalid interval")
                    flat[start:start+length] = value
                    end = start+length
                c.require(np.bincount(flat, minlength=3)[:3].tolist() == records[ident]["proposals"][key],
                          "Unexpected class support")
            put(key, data)


def bundle(downloads):
    # Stable zip members, including timestamps and permissions.
    with ZipFile(downloads / "sky-review.zip", "x") as z:
        for file in sorted(downloads.iterdir()):
            if file.suffix not in (".csv", ".json", ".txt", ".npz"):
                continue
            info = ZipInfo(file.name)
            info.external_attr = 0o600 << 16
            z.writestr(info, file.read_bytes(), compress_type=ZIP_DEFLATED)


def rim_agreement(current, earlier):
    """Diagnostic only. Test right-angle rotations and reflections without correcting any data."""
    c.require(current.shape == earlier.shape == (128, 128) and current.dtype.kind == earlier.dtype.kind == "f"
              and np.isfinite(current).all() and np.isfinite(earlier).all(), "Invalid field pair")
    y, x = np.ogrid[:128, :128]
    radius = np.hypot(y-63.5, x-63.5)
    rim = (radius >= 43) & (radius < 58)

    def pattern(a):
        smooth = (np.roll(a, 1, 0) + np.roll(a, -1, 0) + np.roll(a, 1, 1) + np.roll(a, -1, 1))*.25
        edge = ((a-smooth).clip(-15, 15)*rim).ravel()
        scale = np.linalg.norm(edge)
        return edge/scale if scale else None

    left, right = pattern(current), pattern(earlier)
    if left is None or right is None:
        return dict(best="indeterminate", recorded=None, score=None)
    image = right.reshape(128, 128)
    names = ["identity", "rot90", "rot180", "rot270", "horizontal", "transpose", "vertical", "anti"]
    tests = [float(left @ np.rot90(base, turns).ravel())
             for base in (image, image[:, ::-1]) for turns in range(4)]
    index = int(np.argmax(tests))
    return dict(best=names[index], recorded=tests[0], score=tests[index])


def gray(data):
    with Image.open(io.BytesIO(data)) as photo:
        return np.asarray(photo.convert("L").resize((128, 128), Image.Resampling.BOX), float)


def context_policy(policy):
    """The recorded single-frame fallback reason is only for the post-review page."""
    receipt = c.load_json(swarm.checked(policy / "score" / "verification.json", score.SCORECARD))
    data = c.load_json(swarm.checked(policy / "veto.json", receipt["inputs"]["warnings"]))
    reasons = {}
    for r in data["rows"]:
        old = reasons.setdefault(r["name"], r["history"])
        c.require(old == r["history"], "History policy varied across seeds")
        if old != "paired" and r["camera"] is not None:
            c.require(r["camera"][0] == r["camera"][1], "Unexpected temporal prediction on fallback")
    return reasons


def verify_transfer(path, sha256, relation, plan):
    evidence = c.load_json(swarm.checked(path / "transfer.json", sha256))
    c.require(evidence["study"] == relation and evidence["exploratory"] is True
              and evidence["schema"] == "public-sky-transfer-v1"
              and all(evidence[k] is v for k, v in swarm.FLAGS.items()), "Different transfer check")
    swarm.checked(path / "frames.json", evidence["frames"])
    swarm.checked(plan, evidence["plan"])
    return evidence


def confirm_brief(packet, count):
    """The exported brief must match the text in every sealed assignment."""
    brief = packet.parent / "adjudicate.txt"
    instructions = brief.read_text().strip().splitlines()
    for group in swarm.sealed_groups(count):
        for slot in range(3):
            task = packet / "returns" / f"{group}d{slot}" / "assignment.txt"
            c.require(instructions and task.read_text().strip().splitlines()[:-1] == instructions,
                      "The adjudicator instructions differ from the archived assignment")
    return brief


def agreement_layers(layers, truth, fit, hidden, allowed, evidence):
    """Replay the exploratory veto with only the anchors shown to readers."""
    _, nearest, _ = comparison.simple_rules(np.where(fit, truth, c.UNKNOWN))
    control = hidden & (truth < 3)
    result = {}
    for key in comparison.RECHECK:
        smaller, _ = comparison.corroborate(layers[key], nearest, truth, control, allowed)
        name = "matched_" + key
        c.require(score.counts(allowed, smaller) == evidence["rechecked"][key]
                  and c.agreement(truth, smaller, control).tolist() == evidence["matrix"][name],
                  "Different agreement filter")
        result[name] = c.encode(smaller, allowed)
    return result


def build(audit, history, packet, study, sha256, pilot, pilot_sha256, policy, transfer, transfer_sha256, runs, output):
    stats, records = verify_study(study, sha256)
    first, initial = verify_study(pilot, pilot_sha256)
    diagnostics = verify_transfer(transfer, transfer_sha256, sha256, packet.parent / "corroboration.txt")
    route = context_policy(policy)
    c.require(len(initial) == 50 and len(records) in (50, 248)
              and all(records[ident] == row for ident, row in initial.items()), "Pilot changed")
    sealed = packet.parent / f"sealed-{len(records)}.json"
    reviews = swarm.reopen(packet, sealed, stats["sealed"])
    swarm.checked(packet.parent / "sealed-50.json", first["sealed"])
    c.require(len(reviews) == len(records), "Wrong number of results")
    protocol = packet.parent / "recovery-protocol.txt"
    swarm.checked(protocol, recovery.PROTOCOL)
    tables = c.load_json(swarm.checked(transfer / "frames.json", diagnostics["frames"]))
    swarm.checked(Path(comparison.__file__), diagnostics["source"])
    items, order = c.queue(audit / "viewer", audit / "priority.csv", 248)
    studies, _, _, _ = score.policies(runs, policy, items, order)
    in_scope = {}
    for name, study_data in studies.items():
        parts = [part for key, part in study_data["parts"].items() if key in records]
        in_scope[name] = dict(scored=len(parts), informative=sum(p["gain"] > 1.e-9 for p in parts))
    recovered = dict(**swarm.FLAGS, schema="public-sky-recovery-v1", exploratory=True,
                     protocol=recovery.PROTOCOL, source=c.digest(Path(recovery.__file__).read_bytes()),
                     study=sha256, transfer=transfer_sha256,
                     groups=recovery.check(studies["original"], tables, records))
    output.mkdir(exist_ok=False)
    for file in ("index.html", "view.js", "atlas.css"):
        shutil.copyfile(ASSETS / file, output / file)
    downloads = output / "download"
    frames = output / "frames"
    downloads.mkdir()
    frames.mkdir()
    copies = {
        "summary.json": study / "summary.json",
        "transfer.json": transfer / "transfer.json",
        "transfer-frames.json": transfer / "frames.json",
        "recovery-protocol.txt": protocol,
        "corroboration.txt": packet.parent / "corroboration.txt",
        "pilot.json": pilot / "summary.json",
        "records.json": study / "records.json",
        "sealed.json": sealed,
        "rules.txt": packet.parent / "rules.txt",
        "reader.txt": packet / "readers" / "protocol.txt",
        "adjudicator.txt": confirm_brief(packet, len(records)),
        **{f"{k}.json": study / "drafts" / f"{k}.json" for k in swarm.SCENARIOS},
    }
    for name, file in copies.items():
        shutil.copyfile(file, downloads / name)
    c.save(downloads / "recovery.json", recovered)
    write_csv(downloads / "exposures.csv", records)
    drafts = {}
    for key in swarm.SCENARIOS:
        payload = c.load_json((downloads / f"{key}.json").read_bytes())
        drafts[key] = {r["id"]: r["runs"] for r in payload["items"]}
    samples = []
    filtered = {"matched_"+key: c.empty() for key in comparison.RECHECK}
    for n, item, row, image, prior, seconds, truth, active, allowed, hidden, fit in source.references(audit, history):
        if n not in reviews:
            continue
        ident = item["id"]
        sample = records[ident]
        c.require(sample["number"] == n and sample["rank"] == int(row["rank"]), "Wrong frame")
        layers = swarm.layers(reviews[n])
        labels = {k: drafts[k].get(ident, []) for k in swarm.SCENARIOS}
        c.require(all(c.encode(layer, allowed) == labels[k] for k, layer in layers.items()),
                  "Rendering disagrees with distributed suggestions")
        checks = tables[ident]
        subset = agreement_layers(layers, truth, fit, hidden, allowed, checks)
        for name, runs_list in subset.items():
            if runs_list:
                filtered[name]["items"].append(dict(id=ident, key=item["key"], runs=runs_list))
        a, b, d = [layers[k] for k in swarm.READERS]
        conflict = allowed & ((a != b) | (b != d))
        change = allowed & (layers["majority"] != layers["complete"])
        empty = np.zeros_like(truth)
        panels = dict(id=ident, n=n, labels=labels, filtered=subset,
                      context=c.encode(truth, fit & active), concealed=c.encode(truth, hidden & active),
                      known=c.encode(truth, active), active=c.encode(empty, active),
                      conflict=c.encode(empty, conflict), changes=c.encode(empty, change),
                      notes={k: v["note"] for k, v in reviews[n].items()})
        script(frames / f"{n}.js", "acceptFrame(", panels, ");")
        (frames / f"{n}.png").write_bytes(image)
        (frames / f"{n}.jpg").write_bytes(prior)
        samples.append(dict(id=ident, route=route[row["name"]], rim=rim_agreement(gray(image), gray(prior)),
                            filtered={k: dict(counts=checks["rechecked"][k.removeprefix("matched_")],
                                              hidden=checks["matrix"][k]) for k in filtered},
                            **sample))
    c.require(len(samples) == len(records), "Missing visual record")
    for name, payload in filtered.items():
        counts = c.verify(payload, items)
        expected = {r["id"]: r["filtered"][name]["counts"] for r in samples}
        c.require(counts == {k: v for k, v in expected.items() if sum(v)}, "Changed filtered export")
        c.save(downloads / (name+".json"), payload)
    samples.sort(key=lambda v: v["rank"])
    with (downloads / "context.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["rank", "reader_id", "public_id", "prior_seconds", "history_rule",
                         "strongest_transform", "rim_correlation", "best_rim_correlation"])
        for row in samples:
            check = row["rim"]
            writer.writerow([row["rank"], row["number"], row["id"], row["seconds"], row["route"],
                             check["best"], check["recorded"], check["score"]])
    array_bundle(downloads / "proposals.npz", records, drafts)
    bundle(downloads)
    script(output / "data.js", "const RESULTS=", dict(summary=stats, pilot=first, samples=samples,
                                                       recovery=recovered, inScope=in_scope,
                                                       transfer=diagnostics, transferSha256=transfer_sha256,
                                                       sha256=sha256, pilotSha256=pilot_sha256), ";")
    hashes = {str(f.relative_to(output)): c.digest(f.read_bytes()) for f in output.rglob("*") if f.is_file()}
    manifest = "".join(f"{h}  {k}\n" for k, h in sorted(hashes.items()))
    (output / "SHA256SUMS").write_text(manifest)
    print(c.digest(manifest.encode()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("audit", "history", "packet", "study", "pilot", "policy", "transfer", "runs", "output"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--sha256", required=True)
    cli.add_argument("--pilot-sha256", required=True)
    cli.add_argument("--transfer-sha256", required=True)
    build(**vars(cli.parse_args()))
