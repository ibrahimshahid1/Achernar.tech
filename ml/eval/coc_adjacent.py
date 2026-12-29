"""Offline, non-causal audit of the three extra cold reports in the frozen replay.

Longer sequences are visual context only. No adjacent label or later frame
may enter inference, training, or the survey-only reference.
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image

from ml.data_pipeline.lenghu_bulk_dataset import excluded_dates, filename_timestamp
from ml.eval import coc_campaign as campaign
from ml.eval import coc_decisive as decisive
from ml.eval import coc_label_audit as labels
from ml.eval import coc_motion as motion
from ml.eval import coc_pair_evidence as evidence
from ml.eval import coc_sky_report as sky
from ml.eval.coc_campaign import digest, load_json, require, save
from ml.train.coc_folds import roster

# Key order matches the original blind packets. The two tasks used different codes.
SKY = {"001": "2018-05-22-22-05-26", "002": "2024-02-10-10-26-33", "003": "2020-01-11-20-12-26"}
VIS = {"001": SKY["002"], "002": SKY["003"], "003": SKY["001"]}
WINDOW_SHA = "d85b5bf83d6ed4b2b7126dec2a53cb0be0bb456e1ddc71d5866bf3a724cd950a"
PACKETS = {
    "sky": "ba23e6eb8c9daeb4298e826c261d90251fa9e91271181032462764e3c937c532",
    "visibility": "babc9055269dbba128b1e4dd7c7d86fa7b3c8fd6622379ef763454e20ee8aac4",
}


def fingerprint(files):
    return digest(json.dumps(files, sort_keys=True, separators=(",", ":")).encode())


def window(db, name, mask):
    """Select consecutive original members first. Never step over an ineligible exposure."""
    data = db.execute(
        """SELECT m.source_id,g.mask_id,p.split_group,p.training_eligible,p.exclusion
           FROM members m LEFT JOIN geometry g ON g.sample_id=m.source_id
           LEFT JOIN pairs p ON p.sample_id=m.source_id
           WHERE m.kind='image' AND m.source_id GLOB ? ORDER BY m.source_id""",
        (name[:10] + "-*",),
    ).fetchall()
    names = [r[0] for r in data]
    i = names.index(name)
    require(i >= 6 and i + 6 < len(data), "Incomplete adjacent sequence")
    subset = data[i - 6 : i + 7]
    times = [filename_timestamp(r[0]) for r in data]
    for j, (key, geometry, group, ok, exclusion) in enumerate(subset, i - 6):
        require(
            geometry == mask
            and mask
            and group == "lenghu-filename-date:" + name[:10]
            and ok == 1
            and not exclusion
            and times.count(times[j]) == 1,
            "Ineligible, ambiguous or incompatible neighbor",
        )
        if j > i - 6:
            require(0 < (times[j] - times[j - 1]).total_seconds() <= 1500, "Time discontinuity")
    return [r[0] for r in subset]


def verify_images(args, targets):
    history = load_json((args.history / "manifest.json").read_bytes())
    excluded = excluded_dates(args.human)
    out = {}
    with closing(
        sqlite3.connect(args.database.resolve(strict=True).as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as db:
        for name in targets:
            require(name[:10] not in excluded, "Excluded study date")
            pair = history[name]
            ids = window(db, name, pair["mask_id"])
            images = {k: (args.study / "images" / (k + ".jpg")).read_bytes() for k in ids}
            require(
                ids[5] == pair["previous_id"] and digest(images[ids[5]]) == pair["sha256"],
                "Frozen predecessor changed",
            )
            out[name] = images
    hashes = {k: digest(v) for seq in out.values() for k, v in seq.items()}
    require(
        len(hashes) == len(set(hashes.values())) == 39 and fingerprint(hashes) == WINDOW_SHA,
        "Expected the pinned 39 public JPEG members",
    )
    return out


def link_details(images, name, raw, mask):
    """Check the target's survey rendering against the corresponding public JPEG.

    The segmentation export and bulk JPEG differ slightly. Keep the PNG on
    the exact survey grid for target review. Use neighbors only for viewing.
    """

    def rgb(data):
        with Image.open(io.BytesIO(data)) as image:
            require(image.size == (512, 512), "Changed image size")
            return np.asarray(image.convert("RGB"), dtype=np.int16)

    delta = np.abs(rgb(images[name]) - rgb(raw))
    require(delta.mean() < 2, "Survey and bulk target disagree")
    seen = set()
    frames = []
    previous = None
    for k, blob in images.items():
        image = rgb(blob)
        key = digest(image.tobytes())
        require(key not in seen, "Repeated decoded exposure")
        seen.add(key)
        payload = raw if k == name else blob
        now = sky.base.Exposure(
            k, "LenghuSky-8", mask, filename_timestamp(k), evidence.decode(payload, digest(payload))
        )
        entry = {"name": k, "elapsed": int((now.captured - filename_timestamp(name)).total_seconds())}
        if previous is not None:
            alignment = motion.estimate(now.rgb, previous.rgb)
            entry.update(
                status=sky.reason(now, previous, previous.identifier),
                rim_supported=bool(alignment["supported"]),
                rim_shift=[int(alignment["dx"]), int(alignment["dy"])],
            )
        frames.append(entry)
        previous = now
    return {"target_mean_abs_rgb": float(delta.mean()), "frames": frames}


def needs(row, added=(0, 0, 0), visible_only=0):
    """Sufficient certificates using newly confirmed visible pixels alone.

    For the three cold-only predictions exactly one cloud-error limit
    matters. At fixed known blockage the worst cloud fractions assign
    all gaps (including visible-only marks) to one visible class.
    """
    p, q = row["modes"]["cold_existing"]["predictions"]["q3_span100"]["ratio"]
    n = row["support"]
    a, b, c = [x + y for x, y in zip(row["counts"], added, strict=True)]
    require(
        0 <= a + b + c + visible_only <= n and (4 * p <= q or 4 * p >= 3 * q),
        "Expected a one-sided cloud test",
    )
    label = "cloud" if 4 * p >= 3 * q else "clear"
    numer = 4 * p - q if label == "cloud" else 3 * q - 4 * p
    deficit = max(0, (numer * (n - c) + 4 * q - 1) // (4 * q) - (b if label == "cloud" else a))
    visible_gap = max(0, (7 * n + 9) // 10 - a - b - visible_only)
    return {
        "more_visible": visible_gap,
        "class": label,
        "more_class": deficit,
        "more_blocked_to_fail": max(0, 3 * n // 10 + 1 - c),
        "obstruction": [c / n, 1 - (a + b + visible_only) / n],
        "cloud": [b / (n - c), 1 - a / (n - c)] if n > c else None,
    }


def observations(root, task, stage):
    codes = SKY if task == "sky" else VIS
    pair = []
    hashes = []
    for suffix in ("", "2"):
        folder = root / ("blind-" + task + suffix)
        manifest = {
            str(p.relative_to(folder)): digest(p.read_bytes())
            for p in folder.rglob("*")
            if p.is_file() and p.name not in {"pair.json", "series.json"}
        }
        require(fingerprint(manifest) == PACKETS[task], "Changed reader packet")
        data = (folder / (stage + ".json")).read_bytes()
        result = load_json(data)
        require(result.keys() == codes.keys(), "Incomplete reader return")
        if task == "visibility":
            for r in result.values():
                require(
                    r["base"] in (0, 2) and all(s[0] in (0, 2) for s in r["paint"]),
                    "Visibility cannot imply a sky class",
                )
        pair.append(result)
        hashes.append(digest(data))
    require(pair[0] != pair[1], "Expected two distinct reviews")
    return {name: decisive.agreement([r[k] for r in pair]) for k, name in codes.items()}, hashes


def copy_test(row, active, truth, earlier_mask):
    """Stress test only. How badly could copying a previous mark fail?"""
    out = decisive.review(row, active, truth, earlier_mask)
    cm = np.array(out["control"])
    out["shared_errors"] = int(cm.sum() - cm.trace())
    return out


def decision(row, active, truth, classes, vis):
    only_sky = decisive.review(row, active, truth, classes)
    combined = decisive.review(row, active, truth, classes, vis)
    # Cross-task sensitivity: require all four to support the same visibility
    # state. Only the sky pair supplies a weather class. An abstention by
    # either task now leaves the pixel unassigned.
    agree = (classes != 255) & (vis != 255) & ((classes == 2) == (vis == 2))
    shared = decisive.review(row, active, truth, np.where(agree, classes, 255).astype(np.uint8))
    cms = [np.asarray(combined[key]) for key in ("control", "visibility_control")]
    perfect = all(int(c.trace()) == int(c.sum()) > 0 for c in cms)
    both = perfect and all(int(c[-1, -1]) > 0 and int(c[:-1, :-1].sum()) > 0 for c in cms)
    return {
        "classes": only_sky,
        "combined": combined,
        "intersection": shared,
        "error_free_nonempty": perfect,
        "both_checked": both,
        "strict_delta": combined["delta"] if both else row["cold_minus_registered_bad"],
        "remaining": needs(row, combined["added"], combined["visible_only"]),
    }


def bounds(rows):
    """Aggregate additive outcomes. The other fifteen terms retain survey uncertainty."""
    require(
        len(rows) == 3 and all(r in ([0], [1], [0, 1]) for r in rows), "Expected three cold-only outcomes"
    )
    return {
        "three": [sum(map(min, rows)), sum(map(max, rows))],
        "all_bad_delta": [-15 + sum(map(min, rows)), sum(map(max, rows))],
    }


def editor(args, cohort, images):
    """Build a stand-alone blind packet or evaluate only its manual marks."""
    items, details = {}, {}
    out = args.out
    if args.editor:
        out.mkdir()
        for sub in ("source", "prior"):
            (out / sub).mkdir()
    ordered = sorted(cohort, key=lambda k: digest(("operator/" + k).encode()))
    for i, name in enumerate(ordered, 1):
        code = f"{i:03d}"
        _, active, _, raw = cohort[name]
        sequence = images[name]
        items[code] = decisive.entry(code, active, raw, b"".join(sequence.values()))
        times = [int((filename_timestamp(k) - filename_timestamp(name)).total_seconds()) for k in sequence]
        details[code] = {"sequence": times, "age": -times[5], "rank": i, "related": []}
        if args.editor:
            (out / "source" / (code + ".png")).write_bytes(raw)
            for step, blob in enumerate(sequence.values(), -6):
                if step:
                    stem = code if step == -1 else f"{code}_{step}"
                    (out / "prior" / (stem + ".jpg")).write_bytes(blob)
    if args.manual:
        data = args.manual.read_bytes()
        layers = decisive.manual(load_json(data), items)
        cases = {}
        for code, name in zip(items, ordered, strict=True):
            row, active, truth, _ = cohort[name]
            layer = layers.get(code, np.full_like(truth, 255))
            cases[name] = decisive.review(row, active, truth, layer)
        save(
            out,
            {
                "dev_only": True,
                "training_approved": False,
                "runtime_eligible": False,
                "source": "manual_sensitivity",
                "uses_future_context": True,
                "input": digest(data),
                "revision": decisive.revision(items),
                "cases": cases,
                "conditional": bounds([case["delta"] for case in cases.values()]),
            },
        )
        return
    packet = dict(campaign.empty(), blind=True, revision=decisive.revision(items), items=list(items.values()))
    for filename in ("review.html", "review.js", "draft.js"):
        shutil.copyfile(decisive.ASSETS / filename, out / filename)
    for filename, key, data in [("data.js", "PACKET", packet), ("packet.js", "DETAILS", details)]:
        (out / filename).write_text(f"const {key} = {json.dumps(data)};\n")


def study(args):
    cohort = {
        r["name"]: (r, active, truth, raw)
        for _, r, active, truth, raw, _, _ in decisive.frames(args)
        if r["cold_minus_registered_bad"] == [0, 1]
    }
    require(set(cohort) == set(SKY.values()), "Changed extra-report cohort")
    images = verify_images(args, cohort)
    if args.editor or args.manual:
        editor(args, cohort, images)
        return None
    catalog = {r["sample_id"]: r for r in roster(args.human)[0]}
    history = load_json((args.history / "manifest.json").read_bytes())
    results = {}
    for name, (r, active, truth, raw) in cohort.items():
        item = link_details(images[name], name, raw, history[name]["mask_id"])
        item.update(
            survey=r["counts"],
            support=r["support"],
            needs=needs(r),
            ratio=r["modes"]["cold_existing"]["predictions"]["q3_span100"]["ratio"],
        )
        previous = history[name]["previous_id"]
        if previous in catalog:
            data = labels._read_asset(args.human, catalog[previous], "mask")
            item["copy_stress_only"] = copy_test(r, active, truth, np.array(Image.open(io.BytesIO(data))))
        results[name] = item
    stages = {}
    for stage in ("pair", "series"):
        classes, a = observations(args.study, "sky", stage)
        vis, b = observations(args.study, "visibility", stage)
        cases = {
            name: decision(r, active, truth, classes[name], vis[name])
            for name, (r, active, truth, _) in cohort.items()
        }
        stages[stage] = {
            "hashes": a + b,
            "cases": cases,
            "conditional": bounds([v["combined"]["delta"] for v in cases.values()]),
            "intersection": bounds([v["intersection"]["delta"] for v in cases.values()]),
            "strict": bounds([v["strict_delta"] for v in cases.values()]),
        }
    return {
        "dev_only": True,
        "uses_future_context": True,
        "training_approved": False,
        "runtime_eligible": False,
        "window_sha256": WINDOW_SHA,
        "quorum_sha256": decisive.REPLAY,
        "exposures": results,
        "stages": stages,
        "survey_only": bounds([r["cold_minus_registered_bad"] for r, _, _, _ in cohort.values()]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("human", "database", "history", "replay", "study", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--editor", action="store_true")
    mode.add_argument("--manual", type=Path)
    args = parser.parse_args()
    report = study(args)
    if report is not None:
        save(args.out, report)


if __name__ == "__main__":
    main()
