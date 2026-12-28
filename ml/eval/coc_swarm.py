"""Freeze a blind public-sky review, keeping all marks separate from survey labels.

The three first readers work in isolated contexts. An adjudicator sees
their drawings and notes as hypotheses. The fourth review is not a fourth
independent vote. No prediction or hidden class is read by this module.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from ml.eval import coc_campaign as c


INPUTS = "ddc6767acdae0c96fcbfd2fe514896f5a6a58c419c2709620122cf6091254fda"
RULES = "3d1b11230172fdf8a100000793657686df3397b4098f60f8d833276d30923620"
CARD_RECEIPT = "9731057dc1c1bf743775b6da141f5dad13528dba93cc132ea262bb945be5c9f3"
READERS = ("a", "b", "c")
SCENARIOS = (*READERS, "majority", "fourth", "complete", "supported", "strict", "unanimous")
FLAGS = dict(dev_only=True, training_approved=False, runtime_eligible=False, final_test_used=False)


def checked(path, expected):
    data = path.read_bytes()
    c.require(c.digest(data) == expected, f"Changed {path.name}")
    return data


def journal(packet):
    data = c.load_json(checked(packet / "inputs.json", INPUTS))
    checked(packet.parent / "rules.txt", RULES)
    checked(packet / "readers" / "same-day.json", data["days"])
    manifest = checked(packet.parent / "reader-inputs.sha256", CARD_RECEIPT)
    for line in manifest.decode().splitlines():
        expected, name = line.split("  ")
        checked(packet.parent / name, expected)
    return data


def shard(data, group):
    c.require(type(group) is int and 0 <= group <= 6, "Invalid group")
    if not group:
        return sorted(data["cohorts"]["pilot"])
    return sorted(data["cohorts"]["additional"])[33*(group-1):33*group]


def read_batch(path, ids):
    assignment = (path / "assignment.txt").read_text().strip().splitlines()
    batch = c.load_json((path / "proposals.json").read_bytes())
    c.require(assignment[-1].split() == ids and isinstance(batch, dict)
              and set(batch) == set(ids), f"Incomplete or changed assignment {path.name}")
    return batch


def input_layers(packet, ids, group):
    return {key: read_batch(packet / "returns" / f"{group}{key}", ids) for key in READERS}


def resolve(record, previous):
    """Expand a deliberate edit of a named earlier layer into a normal drawing."""
    if isinstance(record, dict) and isinstance(record.get("base"), str):
        k = record["base"]
        c.require(k in READERS and record.get("sure", False) is None and isinstance(record.get("paint"), list),
                  "Invalid adjudicator reference")
        earlier = previous[k]
        record = dict(record, base=earlier["base"], sure=earlier["sure"],
                      paint=earlier["paint"] + record["paint"])
    return record


def check_sources(packet, archive, ids):
    for n in ids:
        entry = archive[n]
        for field, ext in (("current", "png"), ("previous", "jpg"), ("anchors", "json")):
            checked(packet / "readers" / field / f"{n}.{ext}", entry[field])


def evidence(packet, group, ids, include_fourth=False):
    """Capture the exact instructions, cards, decisions and inputs for each assignment."""
    files = [packet / "readers" / "protocol.txt", *(packet / "readers" / "cards" / f"{n}.png" for n in ids)]
    for k in READERS:
        files.extend(packet / "returns" / f"{group}{k}" / name for name in ("assignment.txt", "proposals.json"))
    if include_fourth:
        for slot in range(3):
            path = packet / "returns" / f"{group}d{slot}"
            files.extend(path / name for name in ("assignment.txt", "notes.json", "proposals.json"))
            files.extend(path / "votes" / f"{n}.png" for n in ids[slot::3])
    return {str(p.relative_to(packet)): c.digest(p.read_bytes()) for p in files}


def prepare(packet, group, instructions):
    """Give each adjudicator exact categorical raster planes for its own assignment."""
    data = journal(packet)
    ids = shard(data, group)
    check_sources(packet, data["archive"], ids)
    readers = input_layers(packet, ids, group)
    initial = evidence(packet, group, ids)
    for slot in range(3):
        home = packet / "returns" / f"{group}d{slot}"
        (home / "planes").mkdir(parents=True, exist_ok=False)
        chosen = ids[slot::3]
        (home / "assignment.txt").write_text(instructions.read_text().strip() + "\n" + " ".join(chosen) + "\n")
        notes = {}
        for n in chosen:
            fields = []
            notes[n] = {}
            for k in READERS:
                record = readers[k][n]
                layer, sure = c.raster(record)
                fields.append((layer + 3 * (~sure).astype(np.uint8)).tobytes())
                notes[n][k] = record["note"]
            (home / "planes" / f"{n}.bin").write_bytes(b"".join(fields))
        c.save(home / "notes.json", notes)
    c.save(packet / f"readings-{group}.json", initial)


def sealed_groups(count):
    c.require(count in (50, 248), "Only the pilot and full queue are eligible")
    return range(1 if count == 50 else 7)


def collect(packet, count):
    data = journal(packet)
    files, reviews = {}, {}
    for group in sealed_groups(count):
        ids = shard(data, group)
        check_sources(packet, data["archive"], ids)
        first = input_layers(packet, ids, group)
        receipts = evidence(packet, group, ids, True)
        initial = c.load_json((packet / f"readings-{group}.json").read_bytes())
        c.require(initial == {k: v for k, v in receipts.items() if f"/{group}d" not in k},
                  "Earlier drawings, instructions or review cards changed during arbitration")
        files.update(receipts)
        for slot in range(3):
            home = packet / "returns" / f"{group}d{slot}"
            chosen = ids[slot::3]
            fourth = read_batch(home, chosen)
            notes = c.load_json((home / "notes.json").read_bytes())
            c.require(notes == {n: {k: first[k][n]["note"] for k in READERS} for n in chosen},
                      "Different visible reasoning")
            for n in chosen:
                previous = {k: first[k][n] for k in READERS}
                for record in (*previous.values(), resolve(fourth[n], previous)):
                    c.raster(record)
                reviews[n] = dict(**previous, fourth=fourth[n])
    c.require(len(reviews) == count, "Repeated or missing exposure")
    return dict(**FLAGS, schema="public-sky-swarm-v1", source=INPUTS, rules=RULES, files=files, reviews=reviews)


def seal(packet, count, output, pilot=None):
    frozen = collect(packet, count)
    if count == 248:
        c.require(pilot is not None, "Require the frozen pilot")
        pilot_data = pilot.read_bytes()
        c.require(c.load_json(pilot_data) == collect(packet, 50), "Pilot changed")
        frozen["pilot"] = c.digest(pilot_data)
    c.save(output, frozen)
    print(c.digest(output.read_bytes()))


def reopen(packet, path, sha256):
    frozen = c.load_json(checked(path, sha256))
    count = len(frozen["reviews"])
    expected = collect(packet, count)
    if count == 248:
        pilot = path.parent / "sealed-50.json"
        expected["pilot"] = c.digest(pilot.read_bytes())
        c.require(c.load_json(pilot.read_bytes()) == collect(packet, 50), "Pilot changed")
    c.require(frozen == expected, "Review changed after freeze")
    return frozen["reviews"]


def interior(area):
    """Square radius three. Compare only pixels inside the raster."""
    c.require(area.ndim == 2 and area.dtype == bool, "Invalid interior mask")
    result = area.copy()
    for _ in range(2):
        source = result.T.copy()
        result = source.copy()
        for offset in (1, 2, 3):
            result[offset:] &= source[:-offset]
            result[:-offset] &= source[offset:]
    return result


def trimmed(labels, accepted):
    layer = np.full_like(labels, c.UNKNOWN)
    for k in (0, 1, 2):
        layer[interior(accepted & (labels == k))] = k
    return layer


def adjudicate(readings):
    """Apply the predeclared rules identically in the pilot and the extension."""
    c.require(len(readings) == 4, "Require exactly three independent reads and one arbitration")
    labels = np.stack([r[0] for r in readings])
    sure = np.stack([r[1] for r in readings])
    c.require(labels.ndim == 3 and labels.shape == sure.shape and sure.dtype == bool
              and labels.dtype == np.uint8 and np.all(labels <= 2), "Invalid review layer")
    a, b, third, fourth = labels
    majority = np.where(a == b, a, third)
    split = (a != b) & (a != third) & (b != third)
    complete = np.where(sure[3] | split, fourth, majority)
    agree = labels == fourth
    same = agree.all(0)
    supported = (sure[:3].sum(0) >= 2) & (~sure[:3] | agree[:3]).all(0) & sure[3]
    strict = same & sure.all(0)
    return dict(zip(READERS, labels[:3], strict=True),
                majority=majority, fourth=fourth, complete=complete,
                supported=trimmed(fourth, supported), strict=trimmed(fourth, strict),
                unanimous=np.where(same, fourth, c.UNKNOWN))


def layers(row):
    c.require(set(row) == {*READERS, "fourth"}, "Missing reader")
    return adjudicate([c.raster(row[k]) for k in READERS] + [c.raster(resolve(row["fourth"], row))])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    distribute = commands.add_parser("prepare")
    distribute.add_argument("--group", type=int, required=True)
    distribute.add_argument("--instructions", type=Path, required=True)
    freeze = commands.add_parser("seal")
    freeze.add_argument("--count", type=int, choices=(50, 248), required=True)
    freeze.add_argument("--output", type=Path, required=True)
    freeze.add_argument("--pilot", type=Path)
    for command in (distribute, freeze):
        command.add_argument("--packet", type=Path, required=True)
    args = vars(cli.parse_args())
    if args.pop("action") == "prepare":
        prepare(**args)
    else:
        seal(**args)


if __name__ == "__main__":
    main()
