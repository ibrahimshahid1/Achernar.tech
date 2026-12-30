"""Metadata rehearsal and prospective paired-outcome power, never a qualification run."""

from __future__ import annotations

import argparse
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from datetime import date, timedelta
from functools import lru_cache
from math import ceil, comb
from pathlib import Path
from statistics import NormalDist

import numpy as np

from ml.data_pipeline.public_common import sha256_file
from ml.eval.coc_campaign import digest, load_json, require, save
from ml.eval.coc_swarm import FLAGS, checked

DATABASE = "2b23bcb26e96dc635f65a01877dbb8a7e37c4128701f116d456c4b2cdfd7011c"
SPLIT = "e040d50019187b59245393f027da9479e9c29c53c808d57a4e4337dd5f239eec"
TEACHER = "9670cb7a6bb8237f12fd784cee751f078f355359d401f409972356937032e14b"
CHANGE = date(2023, 9, 27)
DAY = timedelta(days=1)
SIZES = (64, 128, 256, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 24576)
TRIALS = 20000


def margins(ids):
    return {date.fromisoformat(k[:10]) + delta * DAY for k in ids for delta in (-1, 0, 1)}


def rank(key):
    return digest(("ibr121-rehearsal-v1/" + key).encode())


def frame_index(database, human):
    """Use eligibility already in the frozen index. Do not inspect excluded pairs or teacher logits."""
    with closing(
        sqlite3.connect(database.resolve(strict=True).as_uri() + "?mode=ro&immutable=1", uri=True)
    ) as con:
        rows = con.execute(
            """SELECT p.sample_id, g.mask_id FROM pairs p
               LEFT JOIN geometry g ON p.sample_id=g.sample_id
               WHERE p.training_eligible=1 AND p.exclusion IS NULL
               ORDER BY p.sample_id"""
        )
        groups = defaultdict(list)
        for key, mask in rows:
            when = date.fromisoformat(key[:10])
            if when not in human:
                require(mask, "Missing geometry")
                groups[when].append((key, mask))
    return groups


def select_slots(day, groups):
    """One deterministic target per two-hour bin. No conditioning on predecessor success."""
    bins = [[] for _ in range(4)]
    for offset in (0, 1):
        rows = groups[day + offset * DAY]
        multiplicity = Counter(k[:19] for k, _ in rows)
        for key, mask in rows:
            hour = int(key[11:13]) + 24 * offset
            if 21 <= hour < 29 and multiplicity[key[:19]] == 1:
                bins[(hour - 21) // 2].append((key, mask))
    return [min(batch, key=lambda x: rank("frame/" + x[0])) if batch else None for batch in bins]


def window_catalog(groups):
    """Window requires both filename dates. The clock is a scheduling proxy only."""
    windows = {}
    for d in sorted(groups):
        if d + DAY in groups and not d <= CHANGE <= d + DAY:
            windows[d] = select_slots(d, groups)
    return windows


def strata(d):
    era = "early" if d < CHANGE else "late"
    return f"{era}-Q{(d.month - 1) // 3 + 1}"


def pilot(windows, quota=8):
    """Balanced feasibility sample only. Keep incomplete blocks and missing slots."""
    cells = defaultdict(list)
    for d, slots in windows.items():
        if any(slots):
            cells[strata(d)].append(d)
    require(len(cells) == 8, "Missing a camera era or quarter")
    chosen = []
    for cell in sorted(cells, key=lambda k: (len(cells[k]), k)):
        pool = sorted(cells[cell], key=lambda d: rank("block/" + d.isoformat()))
        n = 0
        for d in pool:
            if any(abs((other - d).days) < 3 for other in chosen):
                continue
            chosen.append(d)
            n += 1
            if n == quota:
                break
        require(n == quota, "Not enough separated source windows")
    return [
        {
            "start": str(d),
            "cell": strata(d),
            "slots": windows[d],
            "anchor_index": int(rank("anchor/" + str(d)), 16) % 4,
        }
        for d in sorted(chosen)
    ]


def inventory(database, legacy):
    require(sha256_file(database) == DATABASE, "Different bulk snapshot")
    data = load_json(checked(legacy / "e4/e4-split.json", SPLIT))["samples"]
    # One training source had no eligible human pixels and is outside both ID lists.
    human = margins(data["fit"] + data["calibration"] + ["2018-05-15-17-19-12"])
    ids = []
    for run in ("e1", "e2"):
        for seed in (17, 18, 19):
            ids = load_json(checked(legacy / run / f"teacher-{seed}" / "teacher_selected_ids.json", TEACHER))
    teacher = margins(ids)
    pool = frame_index(database, human)
    strict = {d: r for d, r in pool.items() if d not in teacher}
    broad = window_catalog(pool)
    narrow = window_catalog(strict)
    # Preserve even partly unused dates for future audits. This draw intentionally
    # uses only teacher-adjacent days as a non-independent, unlabelled rehearsal.
    exposed = {d: w for d, w in broad.items() if d in teacher and d + DAY in teacher}
    draw = pilot(exposed)

    def counts(days, windows):
        return {
            "frames": sum(map(len, days.values())),
            "dates": len(days),
            "date_pairs": len(windows),
            "complete_slots": sum(all(w) for w in windows.values()),
            "contiguous_date_groups": sum(d - DAY not in days for d in days),
        }

    return dict(
        **FLAGS,
        sampling_only=True,
        independent=False,
        astronomical_nights_verified=False,
        teacher_ids=len(ids),
        teacher_dates=len({k[:10] for k in ids}),
        general=counts(pool, broad),
        strict=counts(strict, narrow),
        exposed_windows=len(exposed),
        blocks=draw,
        missing_slots=sum(slot is None for b in draw for slot in b["slots"]),
        missing_anchors=sum(b["slots"][b["anchor_index"]] is None for b in draw),
        inputs={"database": DATABASE, "human": SPLIT, "teacher": TEACHER},
    )


@lru_cache(maxsize=8)
def critical_counts(limit):
    """Exact one-sided .0125 cutoff, Bonferroni over two directions and two endpoints.

    Entries are the minimum wins needed among m discordant independent
    pairs. A cutoff of m+1 makes rejection impossible. Update the exact
    left tail via Pascal's identity and reflect to the right tail.
    """
    low = -1
    tail = 0
    thresholds = [1]
    for n in range(1, limit + 1):
        tail = 2 * tail - (comb(n - 1, low) if low >= 0 else 0)
        while 80 * (tail + comb(n, low + 1)) <= (1 << n):
            low += 1
            tail += comb(n, low)
        thresholds.append(n - low)
    result = np.array(thresholds)
    result.flags.writeable = False
    return result


def exact_pass(wins, losses):
    m = wins + losses
    return wins >= critical_counts(((int(m.max()) // 256) + 1) * 256)[m]


def paired_mae_size(sd, gain, per_night, rho):
    """Planning approximation for numerical quality on matched, fully scored frames.

    Assumes equal cluster sizes and exchangeable within-night errors. The SD
    describes paired absolute-error differences in percentage points.
    """
    require(
        sd > 0 and gain > 0 and type(per_night) is int and per_night >= 1 and 0 <= rho <= 1,
        "Invalid precision scenario",
    )
    z = NormalDist()
    required = (sd * (z.inv_cdf(0.975) + z.inv_cdf(0.8)) / gain) ** 2
    return ceil(required * (1 + (per_night - 1) * rho) / per_night)


def probabilities(changed, benefit, ambiguous):
    """Per independent anchor. Probabilities are fractions, not percentages.

    Half the consequential changes swap good and bad. One quarter
    change only the bad flag, and one quarter only the good flag
    (release vs abstention). A separate set of actually tied anchors
    can look adverse to both endpoints because of unresolved labels.
    """
    require(
        0 < changed <= 1 and 0 <= benefit <= 0.75 * changed and 0 <= ambiguous <= 1 - changed,
        "Infeasible paired alternative",
    )
    win = (1 + benefit / (0.75 * changed)) / 2
    probs = [changed * share * p for share in (0.5, 0.25, 0.25) for p in (win, 1 - win)]
    return [*probs, ambiguous, 1 - changed - ambiguous]


def scenario(changed, benefit, ambiguous, *, sizes=SIZES, trials=TRIALS):
    """Probability of detecting both gains at each fixed horizon, no optional stopping."""
    probs = probabilities(changed, benefit, ambiguous)
    results = []
    for n in sizes:
        rng = np.random.default_rng([121, n, *(round(v * 1e6) for v in (changed, benefit, ambiguous))])
        both, reverse, bad, worse, good, lost, unknown, _ = rng.multinomial(n, probs, size=trials).T
        b = exact_pass(both + bad, reverse + worse + unknown)
        g = exact_pass(both + good, reverse + lost + unknown)
        results.append(
            {"n": n, "bad": float(b.mean()), "good": float(g.mean()), "joint": float((b & g).mean())}
        )
    return {"changed": changed, "gain": benefit, "unresolved": ambiguous, "points": results}


def power():
    return dict(
        **FLAGS,
        simulated=True,
        trials=TRIALS,
        seed=121,
        numerical_planning=[
            {"sd_pp": s, "gain_pp": g, "usable_per_night": m, "rho": r, "nights": paired_mae_size(s, g, m, r)}
            for s in (5, 10, 20)
            for g in (1, 2, 5)
            for m, r in ((1, 0), (4, 0), (4, 0.5), (4, 1))
        ],
        scenarios=[
            scenario(q, d, u)
            for q in (0.03, 0.06)
            for d in (0, 0.005, 0.01, 0.02)
            for u in (0, 0.0025, 0.005)
            if d or not u
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--legacy", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cohort = inventory(args.database, args.legacy)
    args.out.mkdir()
    save(args.out / "schedule.json", cohort)
    save(args.out / "power.json", power())


if __name__ == "__main__":
    main()
