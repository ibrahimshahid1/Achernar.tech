"""Blind, three-reader proposals for the frozen public sky development queue.

Only the separate audit step reads producer labels or model outputs. Agreement
is a triage device. The only exports are unapproved review-tool drafts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SIZE = 512
UNKNOWN = 255
REVISION = "23e9fb63061f4bac6c9e8f03eb45359a50c5c26747b20d6d27e43fa2099f56be"
ORDER = "5ca03832bd6f4b8077818d17355ceb6be05bc2b7d7582ee61a8ce67091b9ea04"
READERS = ("reviewA", "reviewB", "primary")
MODES = (*READERS, "consensus", "unanimous", "majority")
SCHEMA = "achernar-public-sky-drafts-v1"
OPERATOR_SCHEMA = "achernar-public-sky-operator-v1"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_json(payload):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "Duplicate JSON key")
        return obj
    return json.loads(payload, object_pairs_hook=unique)


def save(path, data):
    with path.open("x") as out:
        json.dump(data, out, separators=(",", ":"), allow_nan=False, sort_keys=True)
        out.write("\n")


def allowed_mask(item):
    allowed = np.zeros(SIZE * SIZE, bool)
    runs = item["allowed"]
    require(isinstance(runs, list) and len(runs) % 2 == 0, "Bad eligibility encoding")
    end = 0
    for i, n in zip(runs[::2], runs[1::2], strict=True):
        require(type(i) is type(n) is int and end <= i and n > 0 and i+n <= allowed.size,
                "Overlapping or out-of-range eligibility")
        allowed[i:i+n] = True
        end = i+n
    require(int(allowed.sum()) == item["open"] > 0, "Inconsistent eligible area")
    return allowed.reshape(SIZE, SIZE)


def queue(packet, priority, count):
    """Pin survey revision and sequence, but expose no weights or order to readers."""
    js = (packet / "packet.js").read_bytes()
    require(js.startswith(b"const PACKET=") and js.endswith(b";\n"), "Unrecognized packet")
    meta = load_json(js[13:-2])
    require(meta["schema"] == SCHEMA and meta["size"] == SIZE and meta["dev_only"] is True
            and meta["training_approved"] is False and meta["revision"] == REVISION
            and digest(json.dumps(meta["items"], sort_keys=True).encode()) == REVISION,
            "Unapproved review packet")
    raw = priority.read_bytes()
    require(digest(raw) == ORDER, "Priority order changed")
    ordered = list(csv.DictReader(io.StringIO(raw.decode())))
    entries = {i["id"]: i for i in meta["items"]}
    require(1 <= count <= len(ordered) == len(entries) == 248, "Invalid review size")
    selected = [entries[r["public_id"]] for r in ordered[:count]]
    selected.sort(key=lambda e: digest(("anon-104-" + e["key"]).encode()))
    return {f"{i:03d}": v for i, v in enumerate(selected, 1)}, ordered


def source(packet, item):
    data = (packet / "source" / (item["id"] + ".png")).read_bytes()
    allowed = allowed_mask(item)
    require(digest(data) == item["sha256"] and digest(data+allowed.tobytes()) == item["key"],
            "Changed image or eligibility mask")
    return data, allowed


def prepare(packet, items, dest):
    dest.mkdir(exist_ok=False)
    for number, item in items.items():
        data, _ = source(packet, item)
        (dest / (number + ".png")).write_bytes(data)
    return len(items)


def raster(record):
    """Rasterize ordered PIL shapes. Low-confidence guesses never imply certainty."""
    require(isinstance(record, dict) and set(record) == {"base", "sure", "paint", "note"}
            and isinstance(record["note"], str) and record["note"].strip()
            and isinstance(record["paint"], list), "Malformed image review")

    def fill(k, sure):
        require(type(k) is int and k in (0, 1, 2) and type(sure) is bool, "Invalid class or certainty")
        return k + (0 if sure else 3)

    image = Image.new("L", (SIZE, SIZE), fill(record["base"], record["sure"]))
    draw = ImageDraw.Draw(image)
    for shape in record["paint"]:
        require(isinstance(shape, list) and len(shape) >= 7, "Incomplete region")
        k, sure, tool, *xy = shape
        color = fill(k, sure)
        require(all(type(t) is int and 0 <= t < SIZE for t in xy), "Invalid coordinates")
        if tool == "p":
            require(len(xy) >= 6 and len(xy) % 2 == 0, "Invalid polygon")
            draw.polygon(xy, fill=color)
        elif tool == "e" and len(xy) == 4:
            x, y, a, b = xy
            require(min(a, b) > 0, "Invalid radius")
            draw.ellipse((x-a, y-b, x+a, y+b), fill=color)
        elif tool == "r" and len(xy) == 4:
            require(xy[0] <= xy[2] and xy[1] <= xy[3], "Invalid rectangle")
            draw.rectangle(xy, fill=color)
        else:
            raise ValueError("Unknown region")
    a = np.asarray(image)
    return a % 3, a < 3


def combine(readers):
    """Unanimous and certain plus a three-pixel interior for conservative drafts.

    A three-way split uses the third reader only in the all-pixel scenario.
    Reader names do not order a two-to-one majority. Open is always 255.
    """
    labels = np.stack([x[0] for x in readers])
    sure = np.stack([x[1] for x in readers])
    require(labels.shape == sure.shape == (3, SIZE, SIZE) and labels.dtype == np.uint8
            and sure.dtype == bool and labels.max() <= 2, "Invalid reader layers")
    a, b, c = labels
    same = (a == b) & (a == c)
    accepted = same & sure.all(0)
    safe = np.full_like(a, UNKNOWN)
    for k in (0, 1, 2):
        region = Image.fromarray((accepted & (a == k)).astype(np.uint8))
        safe[np.asarray(region.filter(ImageFilter.MinFilter(7))) > 0] = k
    return dict(zip(READERS, labels, strict=True),
                consensus=safe,
                unanimous=np.where(same, a, UNKNOWN).astype(np.uint8),
                majority=np.where(a == b, a, c))


def encode(image, allowed):
    require(image.shape == allowed.shape and image.dtype == np.uint8 and allowed.dtype == bool
            and np.isin(image, [0, 1, 2, UNKNOWN]).all(), "Invalid output layer")
    a = np.where(allowed, image, UNKNOWN).ravel()
    edges = np.flatnonzero(np.diff(np.r_[np.int16(-1), a.astype(np.int16), np.int16(-1)]))
    return [[int(i), int(j-i), int(a[i])] for i, j in zip(edges[:-1], edges[1:], strict=True)
            if a[i] != UNKNOWN]


def empty():
    return dict(schema=SCHEMA, size=SIZE, revision=REVISION, dev_only=True,
                training_approved=False, draft=True, items=[])


def verify(draft, items):
    """Validate a scenario or count only operator-marked pixels in an editor export."""
    header = empty()
    operator = isinstance(draft, dict) and draft.get("schema") == OPERATOR_SCHEMA
    if operator:
        header["schema"] = OPERATOR_SCHEMA
    require(isinstance(draft, dict) and set(draft) == set(header)
            and all(type(draft[k]) is type(v) and draft[k] == v
                    for k, v in header.items() if k != "items")
            and isinstance(draft["items"], list), "Not a compatible development draft")
    lookup = {r["id"]: r for r in items.values()}
    counts = {}
    seen = set()
    fields = ("runs", "proposals") if operator else ("runs",)
    for row in draft["items"]:
        require(isinstance(row, dict) and set(row) == {"id", "key", *fields}, "Malformed draft image")
        name = row["id"]
        require(isinstance(name, str) and name in lookup and name not in seen and row["key"] == lookup[name]["key"],
                "Unverified or repeated image")
        mask = allowed_mask(lookup[name]).ravel()
        require(all(isinstance(row[field], list) for field in fields)
                and 1 <= sum(len(row[field]) for field in fields) <= mask.sum(), "Invalid run count")
        seen.add(name)
        manual = [0, 0, 0]
        for field in fields:
            end = 0
            for run in row[field]:
                require(isinstance(run, list) and len(run) == 3
                        and all(type(v) is int for v in run), "Invalid run encoding")
                i, n, k = run
                require(k in (0, 1, 2) and end <= i and n > 0 and i+n <= mask.size and mask[i:i+n].all(),
                        "Draft includes locked, overlapping or invalid pixels")
                if field == "runs":
                    manual[k] += n
                mask[i:i+n] = False
                end = i+n
        if sum(manual):
            counts[name] = manual
    return counts


def proposals(items, packet, work):
    readers, checksums = {}, {}
    for name in READERS:
        data = (work / name / "proposals.json").read_bytes()
        checksums[name] = digest(data)
        review = load_json(data)
        require(isinstance(review, dict) and review.keys() == items.keys(), "Incomplete review")
        readers[name] = review
    require(len(set(checksums.values())) == len(READERS), "Duplicated review")
    votes = {name: hashlib.sha256() for name in READERS}
    drafts = {mode: empty() for mode in MODES}
    panels = {}
    for number, item in items.items():
        data, allowed = source(packet, item)
        require((work / "raw" / (number + ".png")).read_bytes() == data, "Review source changed")
        images = [raster(readers[k][number]) for k in READERS]
        for name, (labels, certain) in zip(READERS, images, strict=True):
            votes[name].update(labels.tobytes())
            votes[name].update(certain.tobytes())
        layers = combine(images)
        for mode, draft in drafts.items():
            runs = encode(layers[mode], allowed)
            if runs:
                draft["items"].append(dict(id=item["id"], key=item["key"], runs=runs))
        panels[item["id"]] = layers
    require(len({vote.digest() for vote in votes.values()}) == len(READERS), "Duplicated review votes")
    for draft in drafts.values():
        verify(draft, items)
    return checksums, drafts, panels


def freeze(items, packet, work, dest):
    checksums, drafts, _ = proposals(items, packet, work)
    dest.mkdir(exist_ok=False)
    for mode, draft in drafts.items():
        save(dest / (mode + ".json"), draft)
    save(dest / "freeze.json", dict(
        revision=REVISION, priority_sha256=ORDER, readers=checksums, images=len(items),
        dev_only=True, draft=True, training_approved=False, runtime_eligible=False,
        source=digest(Path(__file__).read_bytes()),
        exports={k: digest((dest / (k+".json")).read_bytes()) for k in drafts},
    ))


def agreement(ref, layer, cells):
    """Rows are producer classes, columns are proposed classes and open."""
    take = cells & (ref < 3)
    a = ref[take].astype(np.int64)
    b = layer[take]
    return np.bincount(4*a + np.where(b == UNKNOWN, 3, b), minlength=12).reshape(3, 4)


def scores(cm):
    table = cm[:, :3]
    rows, cols = table.sum(1), table.sum(0)
    correct = np.diag(table)

    def ratio(n, d):
        return float(n / d) if d else None

    return dict(confusion=cm.tolist(), scored=int(table.sum()), available=int(cm.sum()),
                coverage=ratio(table.sum(), cm.sum()), accuracy=ratio(correct.sum(), table.sum()),
                class_recall=[ratio(x, n) for x, n in zip(correct, cm.sum(1), strict=True)],
                class_conditional_recall=[ratio(x, n) for x, n in zip(correct, rows, strict=True)],
                class_precision=[ratio(x, n) for x, n in zip(correct, cols, strict=True)])


def check_known(items, ordered, panels, root, runs):
    from ml.eval.coc_label_audit import _read_asset
    from ml.eval.coc_prevalence import load_masks
    from ml.train.coc_folds import roster

    human = (root / "human").resolve()
    catalog = {r["sample_id"]: r for r in roster(human)[0]}
    regions = load_masks(root / "geometry_masks.npz")
    blocks = load_json((runs / "risk/17-outer.json").read_bytes())["groups"]
    camera = {f["name"]: f for b in blocks if b["fold"] is not None for f in b["frames"]}
    require(camera.keys() == catalog.keys(), "Different public development roster")
    records = {r["public_id"]: r for r in ordered}
    matrices = {k: np.zeros((3, 4), dtype=np.int64) for k in MODES}
    results = {}
    for item in items.values():
        key = item["id"]
        r = records[key]
        name = r["name"]
        info = catalog[name]
        require(info["split"] == "train" and info["split_group"] == r["episode"]
                and info["image_sha256"] == item["sha256"], "Unexpected image or split")
        mask = np.array(Image.open(io.BytesIO(_read_asset(human, info, "mask"))))
        active = regions[camera[name]["mask"]].numpy().repeat(4, 0).repeat(4, 1)
        eligible = allowed_mask(item)
        require(mask.shape == active.shape == eligible.shape and active.dtype == bool
                and np.isin(mask, [0, 1, 2, UNKNOWN]).all()
                and np.all(~eligible | (active & (mask == UNKNOWN)))
                and np.count_nonzero(active & (mask == UNKNOWN) & ~eligible) == item["held"],
                "Changed ROI or protected labels")
        results[key] = {}
        for k in MODES:
            cm = agreement(mask, panels[key][k], active)
            matrices[k] += cm
            results[key][k] = scores(cm)
    return dict(per_image=results, overall={k: scores(t) for k, t in matrices.items()},
                note="Nonrandom producer overlap. Coverage precedes conditional accuracy. "
                     "Rows are sky, cloud, obstruction. Columns add open. No transfer guarantee.")


def cohort(runs):
    from ml.eval import coc_camera_bounds as bounds

    original = load_json((runs / "camera-bounds.json").read_bytes())
    require(json.loads(json.dumps(bounds.study(runs))) == original, "Frozen study changed")
    rows = []
    for seed in (17, 18, 19):
        for row in load_json((runs / "camera" / f"{seed}.json").read_bytes())["cv"]:
            if row["view"] is None or not sum(row["counts"][:2]):
                continue
            view = row["view"]["camera"]
            if view["visible"] * 10 >= 7 * view["support"]:
                rows.append(dict(name=row["name"], seed=seed, group=row["group"],
                                 counts=row["counts"], support=view["support"]*16, camera=bounds.counts(view)))
    base = original["reports"]["cv"]["primary"]
    require(len(rows) == base["cases"] == 1852 and base["episodes"] == 135
            and base["images"] == 618, "Frozen cohort changed")
    return rows, base


def evaluate(rows, base, additions, ordered):
    """One shared unknown truth per image. Never select or drop cases using a draft."""
    from ml.eval import coc_camera_bounds as bounds

    by_id = {r["public_id"]: r["name"] for r in ordered}
    extra = {by_id[k]: counts for k, counts in additions.items()}
    updated, seen = [], set()
    for row in rows:
        name = row["name"]
        if name in extra:
            seen.add(name)
            counts = [x+y for x, y in zip(row["counts"], extra[name], strict=True)]
            row = dict(row, counts=counts)
        updated.append(row)
    require(seen == set(extra), "Image outside frozen cohort")
    result = bounds.interval_summary(updated)
    a, b = base["free"]
    lo, hi = result["free"]
    require(a-1e-9 <= lo <= hi <= b+1e-9, "Non-nested sensitivity bounds")
    detail = {r["name"]: r for r in result.pop("detail")}
    previous = {r["name"]: r for r in base["detail"]}
    effects = {}
    for r in ordered:
        name = r["name"]
        before, after = previous[name], detail[name]
        effects[r["public_id"]] = dict(
            remaining=after["gain"], removed=before["gain"]-after["gain"],
            change=[x-y for x, y in zip(after["free"], before["free"], strict=True)])
    result.update(pixels=sum(sum(z) for z in extra.values()), reviewed=len(extra),
                  width=hi-lo, reduction=1-(hi-lo)/(b-a), effects=effects)
    return result


def analyze(items, ordered, packet, work, frozen, root, runs, dest):
    checksums, drafts, panels = proposals(items, packet, work)
    receipt = load_json((frozen / "freeze.json").read_bytes())
    require(receipt["source"] == digest(Path(__file__).read_bytes()) and checksums == receipt["readers"]
            and receipt["revision"] == REVISION and receipt["priority_sha256"] == ORDER
            and receipt["images"] == len(items), "Freeze mismatch")
    verified = {}
    for mode, draft in drafts.items():
        saved = (frozen / (mode+".json")).read_bytes()
        require(receipt["exports"][mode] == digest(saved) and load_json(saved) == draft,
                "Export changed after freeze")
        verified[mode] = verify(draft, items)
    rows, base = cohort(runs)
    quality = check_known(items, ordered, panels, root, runs)
    cases = {mode: evaluate(rows, base, counts, ordered) for mode, counts in verified.items()}
    queue_rows = []
    for r in ordered[:len(items)]:
        key = r["public_id"]
        counts = {k: v.get(key, [0, 0, 0]) for k, v in verified.items()}
        eligible = int(r["eligible"])
        require(sum(counts["majority"]) == eligible, "Incomplete full-sensitivity layer")
        a, b, c = (panels[key][k] for k in READERS)
        area = allowed_mask(next(v for v in items.values() if v["id"] == key))
        ties = np.count_nonzero((a != b) & (a != c) & (b != c) & area)
        queue_rows.append(dict(id=key, rank=int(r["rank"]), eligible=eligible, counts=counts,
                               three_way=int(ties), disagree=eligible-sum(counts["unanimous"]),
                               unresolved=eligible-sum(counts["consensus"]),
                               remaining=cases["consensus"]["effects"][key]["remaining"]))
    save(dest, dict(revision=REVISION, freeze=digest((frozen / "freeze.json").read_bytes()),
                    dev_only=True, runtime_eligible=False, training_approved=False, draft=True,
                    unit="Temporal minus current MAE, percentage points",
                    original={k: base[k] for k in ("episodes", "images", "cases", "free")},
                    scenarios=cases, queue=queue_rows, check=quality))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("prepare", "freeze", "audit", "score"))
    cli.add_argument("--packet", type=Path, required=True, help="Directory containing packet.js and source/")
    cli.add_argument("--priority", type=Path, required=True)
    cli.add_argument("--work", type=Path, required=True, help="Contains raw/, reviewA/, reviewB/ and primary/")
    cli.add_argument("--count", type=int, default=50)
    cli.add_argument("--runs", type=Path, help="Frozen E8 camera study directory")
    cli.add_argument("--audit-root", type=Path, help="Contains human/ and geometry_masks.npz")
    cli.add_argument("--draft", type=Path, help="Review-tool file to rescore")
    cli.add_argument("--out", type=Path, help="New JSON file for audit or score")
    args = cli.parse_args()
    items, ordered = queue(args.packet, args.priority, args.count)
    paths = args.work / "frozen"
    if args.action == "prepare":
        prepare(args.packet, items, args.work / "raw")
    elif args.action == "freeze":
        freeze(items, args.packet, args.work, paths)
    elif not args.runs or not args.out:
        cli.error("Scoring requires --runs and --out")
    elif args.action == "audit":
        if not args.audit_root:
            cli.error("Audit requires --audit-root")
        analyze(items, ordered, args.packet, args.work, paths, args.audit_root, args.runs, args.out)
        print(digest(args.out.read_bytes()))
    else:
        if not args.draft:
            cli.error("Score requires --draft")
        for item in items.values():
            source(args.packet, item)
        data = args.draft.read_bytes()
        draft = load_json(data)
        additions = verify(draft, items)
        report = evaluate(*cohort(args.runs), additions, ordered)
        save(args.out, dict(draft=True, dev_only=True, training_approved=False, runtime_eligible=False,
                            draft_sha256=digest(data),
                            annotations="operator_reported" if draft["schema"] == OPERATOR_SCHEMA else "scenario",
                            sensitivity=report))


if __name__ == "__main__":
    main()
