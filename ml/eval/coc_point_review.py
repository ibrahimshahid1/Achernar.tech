"""Prepare and audit a blinded point review of cross-fitted Lenghu reports.

Two readers get different orders of the same images and point sets. The key,
earlier classifier verdicts and sampling strata stay outside the reader folders.
No reader label enters training, acceptance decisions or reference masks.
"""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import io
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw

from ml.eval import coc_decisive as data
from ml.eval.coc_repeatability import truth_bounds

ROSTER = "25c5ea8b91412f8b74c9abc6723a202913ad59f78c3f6cb191b721434a8d0a35"
TYPES = "CSB"  # clear, sky cloud, blocked
READERS = ("east", "west")
LOOKS = (16, 64, 256)


def check(ok, why):
    if not ok:
        raise ValueError(why)


def rng(tag):
    return random.Random("ibr135.v1/" + tag)


def sample_ids(rows, history, catalog):
    targets = [r for r in rows if r["reports"]["bounded"] is None
               and r["truth_outcomes"]["temperature"] == "unknown"]
    used = {r["episode"] for r in targets}
    check(len(rows) == 645 and len(targets) == 28 and len(used) == 22, "Changed development roster")
    selected = {r["name"]: None for r in targets}
    # Sentinel scenes from separate episodes. Include the rare obstruction class.
    for cls in (2, 0, 1):
        candidates = [r for r in rows if r["support"] and history[r["name"]]
                      and r["counts"][cls] * 10 > 3 * r["support"]
                      and not catalog[r["name"]]["conflict_pixels_ignored"]]
        rng(f"sentinel-{cls}").shuffle(candidates)
        for _ in range(4):
            item = next(r for r in candidates if r["episode"] not in used)
            selected[item["name"]] = cls
            used.add(item["episode"])
    return selected


def point_set(mask, active, name, sentinel):
    """Uniform sampling without replacement inside each prespecified stratum."""
    def draw(condition, num, tag):
        indices = np.flatnonzero(active & condition).tolist()
        return rng(tag + name).sample(indices, num)

    if sentinel is not None:
        return draw(mask == sentinel, 24, "sentinel"), []
    plan = draw(mask == 255, LOOKS[-1], "unmarked")
    return plan[:LOOKS[0]] + draw(mask < 3, 8, "check"), plan


def chart(now, prior, seconds, order):
    """Two full views plus 24 current-only, native-pixel crops. No stretching."""
    board = Image.new("RGB", (600, 744), "#16191b")
    pen = ImageDraw.Draw(board)
    for im, x, label in ((prior, 0, f"Earlier by {seconds} s"), (now, 300, "Current")):
        board.paste(im.resize((298, 298), Image.Resampling.LANCZOS), (x, 0))
        pen.text((x+6, 299), label, fill="white")
    for i, idx in enumerate(order):
        y, x = divmod(idx, 512)
        u, v = (i % 6)*100, 318 + (i // 6)*106
        board.paste(now.crop((x-48, y-48, x+49, y+49)), (u, v))
        for axis in (-1, 1):
            for step in range(5, 12):
                for du, dv in ((axis*step, 0), (0, axis*step)):
                    pen.point((u+48+du, v+48+dv), fill="#ff5071")
        pen.text((u+2, v+1), str(i+1), fill="white", stroke_width=1, stroke_fill="black")
    return board


def prepare(root, human, history, database, out):
    rows = [json.loads(line) for line in data.checked(root, ROSTER).splitlines()]
    records, plan = data.folds.roster(human)
    check(data.folds.fingerprint(plan) == data.e8.PLAN_SHA, "Changed fitting episodes")
    catalog = {r["sample_id"]: r for r in records}
    past = data.load_json(data.checked(history / "manifest.json", data.e8.MANIFEST_SHA))
    selected = sample_ids(rows, past, catalog)
    assignments, masks = data.inputs.geometry(database, {n: past[n] for n in selected})
    out.mkdir()
    key = {}
    for reader in READERS:
        (out / reader).mkdir()
    for row in rows:
        name = row["name"]
        if name not in selected:
            continue
        info = catalog[name]
        check(info["split"] == "train" and info["split_group"] == row["episode"]
              and not info["conflict_pixels_ignored"], "Wrong fitting image")
        active = masks[assignments[name]].numpy().repeat(4, 0).repeat(4, 1).astype(bool)
        mask = np.asarray(Image.open(io.BytesIO(data.labels._read_asset(human, info, "mask"))))
        check(active.sum() == row["support"] and data.counts(mask, active) == row["counts"]
              and np.isin(mask, [0, 1, 2, 255]).all(), "Changed support or labels")
        now = Image.open(io.BytesIO(data.labels._read_asset(human, info, "image"))).convert("RGB")
        link = past[name]
        ref = (history / "images" / (link["previous_id"] + ".jpg")).read_bytes()
        age = data.bundle.link(name, link, ref)
        prior = Image.open(io.BytesIO(ref)).convert("RGB")
        points, schedule = point_set(mask, active, name, selected[name])
        rec = dict(sentinel=selected[name], schedule=schedule, episode=row["episode"],
                   counts=row["counts"], support=row["support"], report=row["reports"]["temperature"],
                   truth=[int(mask.flat[i]) for i in points], readers={})
        for reader in READERS:
            names = sorted(selected)
            rng(reader).shuffle(names)
            code = f"{names.index(name)+1:02}"
            order = list(range(len(points)))
            rng(reader+name).shuffle(order)
            path = out / reader / (code+".png")
            chart(now, prior, age, [points[i] for i in order]).save(path)
            rec["readers"][reader] = dict(code=code, order=order, sha256=sha256(path.read_bytes()).hexdigest())
        key[name] = rec
    (out / "key.json").write_text(json.dumps(key, sort_keys=True, indent=2)+"\n")


def unshuffle(entry, reader, folder, by_code):
    meta = entry["readers"][reader]
    code, order = meta["code"], meta["order"]
    check(sorted(order) == list(range(24)), "Invalid point permutation")
    check(sha256((folder / (code + ".png")).read_bytes()).hexdigest() == meta["sha256"],
          "Changed review image")
    marks = by_code[code]
    check(isinstance(marks, str) and len(marks) == 24 and set(marks) <= set(TYPES+"?"), "Invalid marks")
    answer = ["?"] * len(order)
    for i, mark in zip(order, marks, strict=True):
        answer[i] = mark
    return answer


def controls(rows):
    result = {}
    for truth in TYPES:
        votes = [r for r in rows if r["truth"] == truth]
        result[truth] = dict(points=len(votes), scenes=len({r["scene"] for r in votes}))
        for key in (*READERS, "agreement"):
            result[truth][key] = dict(Counter(r[key] for r in votes))
    return result


def required(rec):
    """Exact visible class certificates with the observed blocked count held fixed.

    The two possible extrema assign the remaining unknown area to one sky
    class. A proof of low obstruction additionally needs at least 70% of
    support known visible. More blocked labels could change these budgets.
    """
    from math import ceil
    a, c, b = rec["counts"]
    n = rec["support"]
    p = Fraction(*rec["report"])
    missing = n-a-c-b
    check(truth_bounds([a, c, b], n, p) == "unknown", "Already resolved")
    need_visible = max(0, ceil(Fraction(7*n, 10))-a-c)
    need_clear = max(0, ceil((Fraction(3, 4)-p)*(n-b))-a)
    need_cloud = max(0, ceil((p-Fraction(1, 4))*(n-b))-c)
    return dict(missing=missing, need_visible=need_visible, need_clear=need_clear, need_cloud=need_cloud,
                need=max(need_visible, need_clear+need_cloud),
                blocked_to_fail=3*n//10+1-b, episode=rec["episode"])


def score(folder):
    key = json.loads((folder / "key.json").read_bytes())
    scenes = {f"{i:02}" for i in range(1, 41)}
    marks = {}
    digests = {"key": sha256((folder / "key.json").read_bytes()).hexdigest()}
    for reader in READERS:
        raw = (folder / reader / "answers.json").read_bytes()
        marks[reader] = json.loads(raw)
        digests[reader] = sha256(raw).hexdigest()
        check(set(marks[reader]) == scenes == {r["readers"][reader]["code"] for r in key.values()},
              "Wrong response roster")
    items, budgets, proposals = [], {}, {}
    for name, rec in key.items():
        votes = {r: unshuffle(rec, r, folder / r, marks[r]) for r in READERS}
        if rec["sentinel"] is None:
            budgets[name] = required(rec)
            proposals[name] = []
        for i, cls in enumerate(rec["truth"]):
            responses = {k: v[i] for k, v in votes.items()}
            both = responses["east"] if responses["east"] == responses["west"] else "?"
            stratum = "sentinel" if rec["sentinel"] is not None else "target"
            if cls == 255:
                proposals[name].append(both)
            else:
                items.append(dict(scene=name, stratum=stratum, truth=TYPES[cls], agreement=both, **responses))
    check(len(key) == 40 and len(proposals) == 28 and all(len(v) == 16 for v in proposals.values())
          and len(items) == 512, "Wrong point design")
    results = {}
    for subset in ("sentinel", "target", "all"):
        obs = [r for r in items if subset == "all" or r["stratum"] == subset]
        agreed = [r for r in obs if r["agreement"] != "?"]
        wrong = [r for r in agreed if r["truth"] != r["agreement"]]
        results[subset] = dict(table=controls(obs), checks=len(obs), agreed=len(agreed),
                               wrong=len(wrong), scenes_with_shared_errors=len({r["scene"] for r in wrong}))
    # For planning only. Even if every accepted proposal were exact, what
    # would the survey-only worst-case rule establish with these points?
    hypothetical = Counter()
    for name, values in proposals.items():
        rec = key[name]
        labelled = [k + values.count(cls) for k, cls in zip(rec["counts"], TYPES, strict=True)]
        hypothetical[truth_bounds(labelled, rec["support"], Fraction(*rec["report"]))] += 1
    return dict(sources=digests, audit=results, budgets=budgets, unresolved=len(proposals),
                proposed=dict(Counter(x for row in proposals.values() for x in row)),
                hypothetical_if_exact=dict(hypothetical), accepted_labels=0,
                interpretation="Counts conditional on hidden survey points. Sentinel scenes use "
                "class-enriched sampling. Points share images. Readers are not ground truth.")


def hypergeom_limits(population, draws, observed, tail):
    """Invert two exact hypergeometric tails for a finite unknown population."""
    from scipy.stats import hypergeom
    check(0 <= observed <= draws <= population and draws and 0 < tail < .5, "Invalid sample")

    def lower(x):
        lo, hi = x, population-draws+x
        while lo < hi:
            mid = (lo+hi)//2
            if hypergeom.sf(x-1, population, mid, draws) >= tail:
                hi = mid
            else:
                lo = mid+1
        return lo
    return lower(observed), population-lower(draws-observed)


def planning_bounds(rec, sample):
    """Counterfactual only. Requires complete, correct, uniformly sampled labels.

    Allocate 5% over 28 frames, three fixed looks, three classes and two tails.
    Marginal extremes need not be jointly attainable. The resulting bounds
    are conservative. A selective subset of agent votes is inadmissible.
    """
    check(len(sample) == 3 and all(type(v) is int and v >= 0 for v in sample)
          and sum(sample) in LOOKS, "A complete planned look is required")
    n = rec["support"]
    pop = n-sum(rec["counts"])
    p = Fraction(*rec["report"])
    intervals = [hypergeom_limits(pop, sum(sample), v, .05/(28*len(LOOKS)*6)) for v in sample]
    (al, ah), (cl, ch), (bl, bh) = [(base+lo, base+hi) for (lo, hi), base in
                                     zip(intervals, rec["counts"], strict=True)]
    if 10*bl > 3*n:
        return "bad"
    low = Fraction(cl, max(1, cl+ah))
    high = 1-Fraction(al, max(1, al+ch))
    if high < p-Fraction(1, 4) or low > p+Fraction(1, 4):
        return "bad"
    if 10*bh <= 3*n and low >= p-Fraction(1, 4) and high <= p+Fraction(1, 4):
        return "good"
    return "unknown"


def stress(folder):
    recs = [v for v in json.loads((folder / "key.json").read_bytes()).values() if v["sentinel"] is None]
    check(len(recs) == 28, "Unexpected target count")
    out = {}
    for n in LOOKS:
        cases = {}
        for scenario in ("all_aligned", "mostly_aligned", "mixed", "all_blocked"):
            outcomes = Counter()
            for rec in recs:
                m = n//16
                dominant, other, blocked = dict(all_aligned=(n, 0, 0), mostly_aligned=(14*m, m, m),
                                                 mixed=(8*m, 7*m, m), all_blocked=(0, 0, n))[scenario]
                if Fraction(*rec["report"]) > Fraction(1, 2):
                    dominant, other = other, dominant
                outcomes[planning_bounds(rec, (dominant, other, blocked))] += 1
            cases[scenario] = dict(outcomes)
        out[n] = cases
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "score"))
    for field in ("root", "human", "history", "database", "out", "folder"):
        parser.add_argument("--"+field, type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.root, args.human, args.history, args.database, args.out)
    else:
        result = score(args.folder)
        result["hypothetical_sample_compositions"] = stress(args.folder)
        with args.out.open("x") as handle:
            json.dump(result, handle, indent=2, sort_keys=True)
            handle.write("\n")
