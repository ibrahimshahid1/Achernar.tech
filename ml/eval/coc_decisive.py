"""Blind paired review of the 18 fitting exposures that can change IBR-111's bad-report gap.

No training or operational decisions. Use only the pinned three-approval replay.
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from ml.eval import coc_campaign as campaign
from ml.eval import coc_e8 as e8
from ml.eval import coc_label_audit as labels
from ml.eval import coc_review_bundle as bundle
from ml.eval import coc_risk_inputs as inputs
from ml.eval.coc_campaign import digest, load_json, require, save
from ml.eval.coc_reporting_bounds import outcomes
from ml.eval.coc_swarm import checked
from ml.train import coc_folds as folds

REPLAY = "ce9d7e5dca1736a37a940864a60efeb74520e2b95ed092572035db73db2e7c7f"
ASSETS = Path(__file__).with_name("coc_review_assets")


def selected(replay):
    rows = load_json(checked(replay, REPLAY))["rows"]
    # The other 627 exposures contribute a fixed zero, including joint abstentions.
    targets = [r for r in rows if any(r["cold_minus_registered_bad"])]
    require(len(rows) == 645 and len(targets) == 18, "Unexpected cohort")
    return {
        f"{i:03d}": r
        for i, r in enumerate(sorted(targets, key=lambda r: digest(("IBR-115/" + r["name"]).encode())), 1)
    }


def counts(mask, inside):
    return np.bincount(mask[inside & (mask < 3)], minlength=3).tolist()


def frames(args):
    targets = selected(args.replay)
    records, plan = folds.roster(args.human)
    require(folds.fingerprint(plan) == e8.PLAN_SHA, "Unexpected fitting episodes")
    catalog = {r["sample_id"]: r for r in records}
    past = load_json(checked(args.history / "manifest.json", e8.MANIFEST_SHA))
    history = {r["name"]: past[r["name"]] for r in targets.values()}
    assignments, masks = inputs.geometry(args.database, history)
    for code, r in targets.items():
        name = r["name"]
        info = catalog[name]
        require(
            info["split"] == "train"
            and info["split_group"] == r["episode"]
            and info["conflict_pixels_ignored"] == 0,
            "Only unconflicted development survey masks",
        )
        active = masks[assignments[name]].numpy().repeat(4, 0).repeat(4, 1).astype(bool)
        raw = labels._read_asset(args.human, info, "image")
        truth = np.array(Image.open(io.BytesIO(labels._read_asset(args.human, info, "mask"))))
        require(
            int(active.sum()) == r["support"]
            and counts(truth, active) == r["counts"]
            and np.isin(truth, [0, 1, 2, 255]).all(),
            "Changed camera area or survey counts",
        )
        pair = history[name]
        jpg = (args.history / "images" / (pair["previous_id"] + ".jpg")).read_bytes()
        age = bundle.link(name, pair, jpg)
        other = [k for k, v in targets.items() if k != code and v["episode"] == r["episode"]]
        yield code, r, active, truth, raw, jpg, {"previous_seconds_ago": age, "same_day": other}


def visibility_codes(items):
    ordered = sorted(items, key=lambda k: digest(("v1" + k).encode()))
    return {k: f"{i:03d}" for i, k in enumerate(ordered, 1)}


def prepare(args):
    out = args.out
    out.mkdir()
    (out / "raw").mkdir()
    (out / "previous").mkdir()
    context = {}
    rename = visibility_codes(selected(args.replay)) if args.mode == "visibility" else {}
    for code, _, _, _, raw, jpg, ctx in frames(args):
        if rename:
            code = rename[code]
            ctx["same_day"] = sorted(rename[k] for k in ctx["same_day"])
        (out / "raw" / (code + ".png")).write_bytes(raw)
        (out / "previous" / (code + ".jpg")).write_bytes(jpg)
        context[code] = ctx
    save(out / "context.json", context)
    shutil.copyfile(ASSETS / ("visibility.txt" if rename else "protocol.txt"), out / "protocol.txt")


def assess(row, added, visible_only=0):
    """Minimum number of proposed labels to retract for each feasible change in bad reports.

    Fix a visible count d and cloudy count c. The least deletion cost is the sum
    of the class deficits relative to the augmented counts. In c this is convex
    and minimized at the augmented cloudy count (possibly on a plateau).
    Clamp to the survey interval and also inspect both sides of every accuracy
    boundary. This covers every constant-decision segment, including equality.
    A visibility-only mark fits either sky class. At fixed d its effect is
    simply a floor on the number of visible marks that must be dropped.
    """
    support = row["support"]
    base = row["counts"]
    require(
        len(added) == 3
        and all(type(i) is int and i >= 0 for i in added)
        and type(visible_only) is int
        and visible_only >= 0
        and sum(added) + sum(base) + visible_only <= support,
        "Invalid proposed counts",
    )
    arms = [
        row["modes"][key]["predictions"].get("q3_span100", {}).get("ratio")
        for key in ("cold_existing", "registered")
    ]
    predictions = [a for a in arms if a]
    weights = [w for w, a in zip((1, -1), arms, strict=True) if a]

    def changes(counts):
        return sorted(
            {
                sum(w * v for w, v in zip(weights, flags, strict=True))
                for flags in outcomes(counts, support, predictions)
            }
        )

    fixed = [a + b for a, b in zip(base, added, strict=True)]
    d = np.arange(base[0] + base[1], support - base[2] + 1, dtype=np.int64)
    excess = np.maximum(fixed[2] - (support - d), 0)
    cuts = [(((4 * p - q) * d + 4 * q - 1) // (4 * q), ((4 * p + q) * d) // (4 * q)) for p, q in predictions]
    candidates = [np.full_like(d, fixed[1])]
    for lo, hi in cuts:
        candidates.extend((lo - 1, lo, hi, hi + 1))
    costs = {}
    high = 10 * d < 7 * support
    for x in candidates:
        c = np.clip(x, base[1], d - base[0])
        sky_loss = np.maximum(fixed[0] - (d - c), 0) + np.maximum(fixed[1] - c, 0)
        cost = excess + np.maximum(sky_loss, fixed[0] + fixed[1] + visible_only - d)
        delta = sum(w * (high | (c < lo) | (c > hi)) for w, (lo, hi) in zip(weights, cuts, strict=True))
        for change in (-1, 0, 1):
            if (hit := delta == change).any():
                costs[change] = min(costs.get(change, support), int(cost[hit].min()))
    possible = sorted(k for k, v in costs.items() if v == 0)
    unrestricted = changes(fixed)
    require(
        sorted(costs) == changes(base)
        and possible
        and (set(possible) <= set(unrestricted) if visible_only else possible == unrestricted),
        "Inconsistent shared-sky outcome",
    )
    return {"added": added, "delta": possible, "minimum_retractions": costs}


def agreement(pair):
    """Only the three-pixel interior of both readers' confident same-class marks."""
    (a, sa), (b, sb) = map(campaign.raster, pair)
    out = np.full_like(a, 255)
    for k in range(3):
        region = Image.fromarray(((a == k) & (b == k) & sa & sb).astype(np.uint8))
        out[np.asarray(region.filter(ImageFilter.MinFilter(7))) > 0] = k
    return out


def review(row, active, truth, layer, visibility=None):
    known = active & (truth != 255) & (layer != 255)
    cm = np.bincount(3 * truth[known] + layer[known], minlength=9).reshape(3, 3)
    gaps = active & (truth == 255)
    visible_only = 0
    extra = {}
    if visibility is not None:
        require(np.isin(visibility, [0, 2, 255]).all(), "Expected visibility or obstruction")
        check = active & (truth != 255) & (visibility != 255)
        binary = np.bincount(2 * (truth[check] == 2) + (visibility[check] == 2), minlength=4).reshape(2, 2)
        # Remove contradictory proposals from BOTH layers. A visibility-only
        # vote never supplies a cloud class. Overlap is counted only once.
        conflict = gaps & (visibility != 255) & (layer != 255) & ((layer == 2) != (visibility == 2))
        free = gaps & (layer == 255)
        layer = layer.copy()
        layer[conflict] = 255
        layer[free & (visibility == 2)] = 2
        visible_only = int((free & (visibility == 0)).sum())
        extra = {
            "visibility_control": binary.tolist(),
            "conflicts": int(conflict.sum()),
            "visible_only": visible_only,
        }
    result = assess(row, counts(layer, gaps), visible_only)
    require(
        sorted(result["minimum_retractions"]) == row["cold_minus_registered_bad"], "Frozen outcome mismatch"
    )
    return dict(**result, control=cm.tolist(), **extra)


def entry(code, active, raw, jpg):
    # Send only the full geometric disk. Even the location of survey gaps can reveal a label.
    edges = np.flatnonzero(np.diff(np.r_[False, active.ravel(), False]))
    runs = [[int(a), int(b - a)] for a, b in edges.reshape(-1, 2)]
    key = digest((code + digest(raw) + digest(jpg) + digest(active.tobytes())).encode())
    return {"id": code, "key": key, "open": int(active.sum()), "allowed": [v for run in runs for v in run]}


def revision(items):
    return digest(("blind-18-v1/" + REPLAY + "".join(items[k]["key"] for k in sorted(items))).encode())


def editor(args):
    out = args.out
    out.mkdir()
    (out / "source").mkdir()
    (out / "prior").mkdir()
    items, details = {}, {}
    for code, _, active, _, raw, jpg, ctx in frames(args):
        (out / "source" / (code + ".png")).write_bytes(raw)
        (out / "prior" / (code + ".jpg")).write_bytes(jpg)
        items[code] = entry(code, active, raw, jpg)
        details[code] = {"rank": int(code), "age": ctx["previous_seconds_ago"], "related": ctx["same_day"]}
    packet = dict(campaign.empty(), blind=True, revision=revision(items), items=list(items.values()))
    for path in ("review.html", "review.js", "draft.js"):
        shutil.copyfile(ASSETS / path, out / path)
    for key, data, filename in [("PACKET", packet, "data.js"), ("DETAILS", details, "packet.js")]:
        (out / filename).write_text(f"const {key} = {json.dumps(data)};\n")


def manual(data, items):
    require(
        data.get("schema") == campaign.OPERATOR_SCHEMA and data.get("revision") == revision(items),
        "A matching independent editor export is required",
    )
    # Reuse the original editor's structural validation with this packet's own
    # anonymous keys and masks. Keep the original, source-pinned verifier intact.
    campaign.verify(dict(data, revision=campaign.REVISION), items)
    layers = {}
    for item in data["items"]:
        require(not item["proposals"], "Manual review rejects suggested marks")
        a = np.full((512, 512), 255, dtype=np.uint8)
        for i, n, k in item["runs"]:
            a.ravel()[i : i + n] = k
        layers[item["id"]] = a
    return layers


def summarize(rows):
    # Cold issued 144 versus 148 with history in the pinned replay.
    lo = sum(min(row["delta"]) for row in rows)
    hi = sum(max(row["delta"]) for row in rows)
    cm = np.sum([r["control"] for r in rows], axis=0)
    return {
        "bad_delta": [lo, hi],
        "good_delta": [-4 - hi, -4 - lo],
        "resolved": sum(len(r["delta"]) == 1 for r in rows),
        "open_pixels": sum(r["open"] for r in rows),
        "added": sum(sum(r["added"]) + r.get("visible_only", 0) for r in rows),
        "control": cm.tolist(),
        "control_agree": int(np.trace(cm)),
        "control_total": int(cm.sum()),
    }


def visibility_layers(files, items):
    # A separately blinded pairing, with its own reproducible permutation.
    pair = [load_json(file) for file in files]
    require(
        len(pair) == 2 and pair[0] != pair[1] and all(set(p) == set(items) for p in pair),
        "Expected two complete, distinct visibility reviews",
    )
    result = {}
    for k, code in visibility_codes(items).items():
        values = [p[code] for p in pair]
        for v in values:
            require(
                v["base"] in (0, 2) and all(a[0] in (0, 2) for a in v["paint"]),
                "Visibility protocol does not distinguish clouds",
            )
        result[k] = agreement(values)
    return result


def screened_rows(rows, keys, *, both=False):
    """Require a perfect nonempty overlap, optionally on both visibility classes."""

    def matches(matrix):
        cm = np.asarray(matrix)
        if np.trace(cm) != cm.sum() or cm.sum() == 0:
            return False
        return not both or (cm[-1, -1] > 0 and cm[:-1, :-1].sum() > 0)

    clean = [r["id"] for r in rows if all(matches(r[key]) for key in keys)]
    screened = []
    for row in rows:
        if row["id"] in clean:
            screened.append(row)
        else:
            screened.append(
                dict(row, delta=row["survey"], added=[0, 0, 0], visible_only=0, control=[[0] * 3] * 3)
            )
    return clean, summarize(screened)


def score(args):
    cohort = list(frames(args))
    items = {k: entry(k, a, raw, jpg) for k, _, a, _, raw, jpg, _ in cohort}
    require(bool(args.readers) != bool(args.manual), "Supply two reader files or one editor export")
    files = [p.read_bytes() for p in args.readers or [args.manual]]
    if args.readers:
        pair = [load_json(file) for file in files]
        require(
            pair[0] != pair[1] and all(set(p) == set(items) for p in pair),
            "Expected two distinct complete readings",
        )
        layers = {k: agreement([p[k] for p in pair]) for k in items}
    else:
        layers = manual(load_json(files[0]), items)
    visibility = {}
    if args.visibility:
        require(args.readers, "Keep operator drafts independent")
        more = [p.read_bytes() for p in args.visibility]
        visibility = visibility_layers(more, items)
        files.extend(more)
    rows = []
    for k, row, active, truth, *_ in cohort:
        layer = layers.get(k, np.full_like(truth, 255))
        result = review(row, active, truth, layer, visibility.get(k))
        rows.append(
            dict(
                id=k,
                name=row["name"],
                survey=row["cold_minus_registered_bad"],
                open=row["support"] - sum(row["counts"]),
                **result,
            )
        )
    # A stricter diagnostic drops all proposals for frames with even one concealed
    # survey error, or no overlap. Passing a control never proves unlabelled sky.
    controls = ["control", "visibility_control"] if visibility else ["control"]
    clean, screened = screened_rows(rows, controls)
    both, strict = screened_rows(rows, controls, both=True)
    save(
        args.out,
        {
            "dev_only": True,
            "training_approved": False,
            "runtime_eligible": False,
            "source": "paired_ai_sensitivity" if args.readers else "editor_sensitivity",
            "replay": REPLAY,
            "revision": revision(items),
            "inputs": list(map(digest, files)),
            "summary": summarize(rows),
            "screened": screened,
            "clean_controls": clean,
            "both_classes": strict,
            "both_controls": both,
            "rows": rows,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "visibility", "score", "editor"])
    for key in ["replay", "human", "history", "database", "out"]:
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--readers", nargs=2, type=Path)
    parser.add_argument("--visibility", nargs=2, type=Path)
    parser.add_argument("--manual", type=Path)
    args = parser.parse_args()
    {"prepare": prepare, "visibility": prepare, "editor": editor, "score": score}[args.mode](args)


if __name__ == "__main__":
    main()
