"""Audit blind proposals. Visibility and sky votes are separate, never reference labels."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval.coc_trex_review import POINTS, READERS


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("Repeated response key")
    return dict(pairs)


def decode(key, readings):
    if set(key) != set(READERS) or set(readings) != set(READERS):
        raise ValueError("Incomplete reader set")
    answers, metadata = defaultdict(dict), {}
    for reader in READERS:
        packet = key[reader]
        if (set(packet) != {f"{i:02d}" for i in range(1, 25)}
                or set(readings[reader]) != set(packet)):
            raise ValueError("Reader roster mismatch")
        alphabet = "SC?" if reader.startswith("sky") else "VB?"
        for token, item in packet.items():
            label = readings[reader][token]
            if not isinstance(label, str) or len(label) != len(POINTS) or set(label) - set(alphabet):
                raise ValueError("Invalid reader response")
            ref = (item["kind"], item["id"])
            if metadata.setdefault(ref, item) != item or reader in answers[ref]:
                raise ValueError("Mismatched review keys")
            answers[ref][reader] = label
    if (Counter(k for k, name in metadata) != {"control": 9, "target": 12, "repeat": 3}
            or any(set(value) != set(READERS) for value in answers.values())
            or any(("target", name) not in metadata for kind, name in metadata if kind == "repeat")):
        raise ValueError("Missing review control")
    return answers, metadata


def proposal(a, b, v, w):
    if v == w == "B" and a == b == "?":
        return "B"
    if v == w == "V" and a == b and a in "SC":
        return a
    return "?"


def votes(row, repeated=None):
    said = ["".join(row[r][i] for r in READERS) for i in range(len(POINTS))]
    result = "".join(proposal(*x) for x in said)
    if repeated is not None:
        result = "".join(y if all(row[r][i] == repeated[r][i] for r in READERS) else "?"
                         for i, y in enumerate(result))
    return result


def evaluate(key, readings):
    answers, metadata = decode(key, readings)
    controls = {r: defaultdict(Counter) for r in (*READERS, "combined")}
    repeats = {r: Counter() for r in READERS}
    by_site, rows = defaultdict(Counter), []
    for (kind, name), item in metadata.items():
        row = answers[kind, name]
        if kind == "control":
            for reader, text in {**row, "combined": votes(row)}.items():
                for truth, guess in zip(item["truth"], text, strict=True):
                    if truth != "?":
                        controls[reader][truth][guess] += 1
        if kind == "repeat":
            for reader, text in row.items():
                for before, after in zip(answers["target", name][reader], text, strict=True):
                    outcome = ("same_unknown" if before == after == "?" else
                               "same_decided" if before == after else "changed")
                    repeats[reader][outcome] += 1
        if kind == "target":
            repeat = answers.get(("repeat", name))
            grid = votes(row, repeat)
            by_site[item["camera"]].update(grid)
            rows.append(dict(id=name, proposals=grid, repeated=repeat is not None))
    return dict(reference_eligible=False, training_eligible=False, label_key="S clear, C cloud, B blocked, ? unresolved",
                proposals=sorted(rows, key=lambda r: r["id"]), site_counts=by_site,
                counts=sum(by_site.values(), Counter()), controls=controls, repeats=repeats)


def run(packets, readings, out):
    if out.exists():
        raise FileExistsError(out)
    path = packets / "private.json"
    data = json.loads(path.read_text(), object_pairs_hook=unique)
    if data["panels"] != {str(p.relative_to(packets)): sha256_file(p) for p in packets.glob("*/*.jpg")}:
        raise ValueError("Changed blind packet")
    paths = {r: readings / (r+".json") for r in READERS}
    results = evaluate(data["key"], {r: json.loads(p.read_text(), object_pairs_hook=unique) for r, p in paths.items()})
    results["receipts"] = {r: sha256_file(p) for r, p in paths.items()}
    results.update(packet=sha256_file(path), code=sha256_file(__file__))
    write_json(out, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("packets", "readings", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(**vars(parser.parse_args()))
