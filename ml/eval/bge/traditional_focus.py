"""Offline representative HFR acquisition and curve-fit baselines."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import median, mean

import numpy as np

from . import coarse_focus, coarse_sweeps as sweeps, metrics, profile_sweeps as profiles


FRESH_SEEDS = (1726431201, 1726431217, 1726431253)
BUDGETS = {21: 600, 42: 1200, 63: 2100}
SCHEDULES = {"7x25": (7, 25), "7x50": (7, 50), "13x50": (13, 50), "17x50": (17, 50), "21x50": (21, 50)}
MODES = ("observed", "bracketed_observed", "quadratic", "v_curve", "hyperbola", "best", "best_guarded")
ORIGINAL_ROOTS = ("ibr80-coarse-focus", "ibr80-coarse-replication")
FINAL_POLICY = "e804382f9ff97ee778a4ffb2ff44f18c72e4c28c06ebdaedbad78c07111ff027"


def station_columns(frames):
    columns = defaultdict(list)
    for row in frames:
        hfr = row["hfr"]
        columns[row["position"]].append(hfr if profiles.clean_hfr(hfr) and row["star_count"] > 0 else None)
    return dict(columns)


def station_medians(columns, *, quorum=True):
    values = {}
    for x, widths in sorted(columns.items()):
        valid = [width for width in widths if width is not None]
        if len(valid) >= (len(widths) // 2 + 1 if quorum else 1):
            values[x] = median(valid)
    return values


def _r_squared(actual, predicted):
    total = float(np.sum((actual - np.mean(actual))**2))
    return 0. if total <= 1e-12 else float(1. - np.sum((actual - predicted)**2) / total)


def _quadratic(x, y):
    a, b, c = np.polyfit(x, y, 2)
    if a <= 0:
        return []
    optimum = -b / (2 * a)
    return [(optimum, float(np.polyval([a, b, c], optimum)), np.polyval([a, b, c], x))]


def _v_curves(x, y):
    curves = []
    for split in range(2, len(x) - 1):
        ml, bl = np.polyfit(x[:split], y[:split], 1)
        mr, br = np.polyfit(x[split:], y[split:], 1)
        if not ml < 0 < mr:
            continue
        optimum = (br - bl) / (ml - mr)
        if not x[split - 1] <= optimum <= x[split]:
            continue
        prediction = np.where(x < optimum, ml*x+bl, mr*x+br)
        curves.append((optimum, ml * optimum + bl, prediction))
    return curves


def _hyperbola(x, y):
    fit = metrics.fit_hyperbola(x, y, max_iter=80)
    if fit["status"] != "completed" or not np.isfinite([fit["p0"], fit["a_px"], fit["b_steps"]]).all():
        return []
    p0, a, b = fit["p0"], fit["a_px"], fit["b_steps"]
    return [(p0, a, metrics.hyperbola(x, a, p0, b))]


def conventional_fit(frames, mode="best", min_confidence=.60):
    """Fit per-position HFR medians, with two supported stations on each flank.

    The loose observed minimum is a diagnostic. Curve modes use a majority
    of valid repeats at each station. `best_guarded` adds the same direct
    contradiction veto as the staged solver; `best` exposes fit-only behavior.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown conventional estimator {mode}")
    columns = station_columns(frames)
    values = station_medians(columns, quorum=mode != "observed")
    base = dict(status="failed", best_position=None, optimum=None, r_squared=None,
                model=None, n_valid_positions=len(values), reason="no_width")
    if not values:
        return base
    observed = min(values, key=values.__getitem__)
    if mode == "observed":
        return dict(base, status="converged", best_position=observed, optimum=float(observed), model=mode, reason=None)
    if len(values) < 5:
        return dict(base, reason="insufficient_positions")
    x = np.asarray(list(values), dtype=float)
    y = np.asarray(list(values.values()), dtype=float)
    if mode == "bracketed_observed":
        low = values[observed]
        if (list(values.values()).count(low) != 1 or
                sum(p < observed and w > low for p, w in values.items()) < 2 or
                sum(p > observed and w > low for p, w in values.items()) < 2):
            return dict(base, reason="unbracketed_observed")
        return dict(base, status="converged", best_position=observed, optimum=float(observed), model=mode, reason=None)
    origin, scale = float(np.mean(x)), float(np.ptp(x))
    z = (x - origin) / scale
    candidates = []
    fitters = {"quadratic": _quadratic, "v_curve": _v_curves, "hyperbola": _hyperbola}
    for name, fit in fitters.items():
        if mode not in (name, "best", "best_guarded"):
            continue
        for p, height, prediction in fit(z, y):
            if not (math.isfinite(float(p)) and math.isfinite(float(height)) and height > 0.):
                continue
            if np.count_nonzero(z < p) < 2 or np.count_nonzero(z > p) < 2:
                continue
            score = _r_squared(y, prediction)
            if score >= min_confidence:
                candidates.append((score, float(p)*scale + origin, name))
    if not candidates:
        return dict(base, reason="no_bracketed_confident_fit")
    score, optimum, name = max(candidates, key=lambda a: a[0])
    common = dict(optimum=optimum, r_squared=score, model=name)
    if mode == "best_guarded" and coarse_focus._contradicted_fine_minimum(columns, optimum):
        return dict(base, **common, reason="contradicted_minimum")
    return dict(base, **common, status="converged", best_position=math.floor(optimum + .5), reason=None)


def route(path, targets):
    """Monotone intermediate waypoints for transfers greater than 500 steps."""
    path = list(path)
    for target in targets:
        while abs(target - path[-1]) > 500:
            path.append(path[-1] + (500 if target > path[-1] else -500))
        if target != path[-1]:
            path.append(target)
    return path


def travel(path):
    return sum(abs(b-a) for a, b in zip(path, path[1:]))


def grid(start, stations, step):
    radius = stations // 2
    return [start + step * i for i in range(-radius, radius + 1)]


def _expansion_positions(positions, frames):
    values = station_medians(station_columns(frames))
    if not values:
        return []
    left, right = min(positions), max(positions)
    # Follow a decreasing sampled edge when it exists. Otherwise extend the
    # lower measured flank first, breaking ties by the shorter transfer.
    def ordering(edge, direction):
        inner = edge - 50 * direction
        is_declining = edge in values and inner in values and values[edge] < values[inner]
        return not is_declining, values.get(edge, math.inf), abs(edge - positions[-1])
    sides = [(left, -1), (right, 1)]
    return [edge + 50*direction for edge, direction in sorted(sides, key=lambda s: ordering(*s))]


def run_conventional(start, measure, *, schedule="7x50", mode="best", exposure_cap=21, travel_cap=600,
                     max_extent=500, exposures=3):
    """Execute a representative conventional scan using the width callback.

    Each expansion acquires a new absolute position in the same initial
    stream. Fit results and restore moves stay inside the declared budgets.
    """
    if type(start) is not int or not 0 <= start <= 50000 or exposures < 1:
        raise ValueError("Invalid position or repeated exposure count")
    if schedule == "expanding":
        stations, step = 7, 50
    elif isinstance(schedule, tuple) and len(schedule) == 2 and schedule[1] == 50 and schedule[0] in range(7, 22, 2):
        stations, step = schedule
    elif schedule in SCHEDULES:
        stations, step = SCHEDULES[schedule]
    else:
        raise ValueError(f"Unknown acquisition schedule {schedule}")
    path, positions, frames = [start], [], []

    def affordable(points):
        move = route(path, points)
        supported = positions + points
        return (len(supported)*exposures <= exposure_cap and all(0 <= p <= 50000 for p in points)
                and all(abs(p-start) <= max_extent for p in points)
                and travel(move) + abs(move[-1] - start) <= travel_cap)

    def capture(points):
        rows = list(measure("coarse", points))
        if Counter(r["position"] for r in rows) != Counter({point: exposures for point in points}):
            raise ValueError("Callback did not deliver every requested exposure")
        positions.extend(points)
        frames.extend(rows)
        path[:] = route(path, points)

    first = grid(start, stations, step)
    if not affordable(first):
        fit = dict(status="failed", best_position=None, reason="budget_preflight", n_valid_positions=0)
    else:
        capture(first)
        fit = conventional_fit(frames, mode)
        while schedule == "expanding" and fit["best_position"] is None:
            options = _expansion_positions(positions, frames)
            choice = next((x for x in options if affordable([x])), None)
            if choice is None:
                break
            capture([choice])
            fit = conventional_fit(frames, mode)
    final = fit["best_position"] if fit["best_position"] is not None else start
    end = route(path, [final])
    if travel(end) > travel_cap:
        fit = dict(fit, status="failed", best_position=None, reason="final_travel_budget")
        end = route(path, [start])
    path = end
    return dict(fit, path=path, travel=travel(path), frame_count=len(frames), positions=positions,
                frame_ids=[r["frame_id"] for r in frames])


def read_rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def study_lock(base, binary):
    protocols = {name: sweeps.read_json(base / name / "protocol.json") for name in ORIGINAL_ROOTS}
    if any(document["bge_binary_sha256"] != profiles.sha(binary) for document in protocols.values()):
        raise ValueError("Historical frame receipts use another BGE binary")
    if profiles.sha(Path(coarse_focus.__file__)) != FINAL_POLICY:
        raise ValueError("Expected the locked post-veto staged policy")
    sources = {}
    for cohort in ("focus", "replication"):
        folder = base / "ibr80-coarse-final" / cohort
        sources[cohort] = {name: profiles.sha(folder / name) for name in ("whole-requests.json", "whole-replies.json")}
    archived_seeds = {name: document["seeds"] for name, document in protocols.items()}
    return dict(archived_seeds=archived_seeds, fresh_seeds=list(FRESH_SEEDS), fields=list(sweeps.FAMILIES),
                nominal_offsets=list(sweeps.START_OFFSETS), focus_accuracy_steps=[12.5, 25, 50],
                initial_error_bands="near <=75; intermediate >75 to <=175; far >175 actual steps",
                exposures_per_station=sweeps.EXPOSURES, common_budgets=BUDGETS, schedules=SCHEDULES,
                staged_modes=["no_recovery", "default_recovery", "sparse_recovery"],
                standard_modes=list(MODES), primary_width="Rust accepted whole-pixel HFR median",
                primary_static_estimator="best_guarded", primary_adaptive_estimator="best_guarded",
                realized_budget_baseline="largest centered odd 50-step grid within staged realized frames and round-trip travel; offline conditional comparison",
                staging_cost="Budget preflight reserves captures and a return to the start. A final solution move outside budget abstains. 21-frame staged cannot finish; 42-frame stage policy has no recovery.",
                conventional_cost="Same preflight and final-transfer rules as staged. Conventional transfers split monotonically at 500 steps; no hardware settle or verification frame cost",
                inputs={name: profiles.sha(base / name / "frame-cache.jsonl") for name in ORIGINAL_ROOTS},
                archived_solve_hashes=sources, bridge_sha256=profiles.sha(binary), policy_sha256=FINAL_POLICY,
                dev_only=True,
                representative_sources=["https://kstars-docs.kde.org/en/user_manual/ekos-focus.html",
                                        "https://www.nighttime-imaging.eu/docs/master/site/advanced/autofocus/"],
                pair_method="same original initial-stage exposure at equal absolute position; staged recovery and fine use distinct exposure streams")


def cache_with_archives(output, base, binary, lock):
    cache = sweeps.FrameCache(output, binary, False)
    active = len(cache.rows)
    for name, expected in lock["inputs"].items():
        path = base / name / "frame-cache.jsonl"
        if profiles.sha(path) != expected:
            raise ValueError(f"Archive changed: {path}")
        for row in read_rows(path):
            key = row["frame_id"]
            if key in cache.rows and cache.rows[key] != row:
                raise ValueError(f"Conflicting frame receipt {key}")
            cache.rows[key] = row
    return cache, active


def prepare(output, base, binary):
    output.mkdir(parents=True, exist_ok=True)
    lock = json.loads(json.dumps(study_lock(base, binary)))
    destination = output / "protocol.json"
    if destination.exists():
        if sweeps.read_json(destination) != lock:
            raise ValueError("Study differs from frozen protocol")
    else:
        profiles.dump(destination, lock)
        (output / "protocol-source.py").write_bytes(Path(__file__).read_bytes())
    cache, active = cache_with_archives(output, base, binary, lock)
    seeds = [s for group in lock["archived_seeds"].values() for s in group] + list(FRESH_SEEDS)
    stations = sorted({p for d in sweeps.START_OFFSETS for n, step in ((21, 50), (7, 25))
                       for p in grid(profiles.START + d, n, step)})
    for seed in seeds:
        for field in sweeps.FAMILIES:
            cache.measure(field, seed, "coarse", stations, "whole")
        print(f"Prepared shared initial frames for seed {seed}", flush=True)
    profiles.dump(output / "prepare-receipt.json", dict(cache_rows=len(cache.rows),
                  new_rows=len(read_rows(cache.path)) if cache.path.exists() else 0, starting_local_rows=active))


def _solver_key(request):
    return json.dumps([request["start_position"], request["step_size"], request["samples"]],
                      sort_keys=True, separators=(",", ":"), allow_nan=False)


class CachedRust:
    def __init__(self, binary, output, base, lock):
        self.fresh = coarse_focus.RustBridge(binary, output)
        self.replies = {}
        self.counts = Counter()
        for cohort, verified in lock["archived_solve_hashes"].items():
            folder = base / "ibr80-coarse-final" / cohort
            self._load(folder / "whole-requests.json", folder / "whole-replies.json", verified)
        for name in lock["archived_seeds"]:
            folder = base / name / "whole"
            self._load(folder / "direct-25-requests.json", folder / "direct-25-responses.json")

    def _load(self, request_path, reply_path, verified=None):
        if verified is not None:
            assert {p.name: profiles.sha(p) for p in (request_path, reply_path)} == verified
        requests, replies = map(sweeps.read_json, (request_path, reply_path))
        assert len(requests) == len(replies)
        for request, reply in zip(requests, replies):
            coarse_focus._validate_reply(request, reply)
            key = _solver_key(request)
            if key in self.replies:
                assert dict(self.replies[key], id=reply["id"]) == reply
            self.replies[key] = reply

    def __call__(self, request):
        key = _solver_key(request)
        if key in self.replies:
            self.counts["cached"] += 1
            reply = dict(self.replies[key], id=request["id"])
            coarse_focus._validate_reply(request, reply)
            return reply
        self.counts["measured"] += 1
        reply = self.fresh(request)
        self.replies[key] = reply
        return reply


def _station_receipt(result, start, frame_cap, travel_cap):
    """Replay stage entry preflight without observing widths after a declined stage."""
    path, ids, positions = [start], [], []
    for stage in result["requests"]:
        proposed = coarse_focus._route(path, stage["positions"], stage["center"])
        reserve = route(proposed, [start])
        if len(ids) + len(stage["frames"]) > frame_cap or travel(reserve) > travel_cap:
            final = route(path, [start])
            return dict(status="failed", best_position=None, reason="budget_preflight", path=final,
                        travel=travel(final), frame_count=len(ids), frame_ids=ids, positions=positions)
        path = proposed
        ids.extend(row["frame_id"] for row in stage["frames"])
        positions.extend(stage["positions"])
    assert len(ids) <= frame_cap
    if result["travel"] > travel_cap:
        final = route(path, [start])
        return dict(status="failed", best_position=None, reason="final_travel_budget", path=final,
                    travel=travel(final), frame_count=len(ids), frame_ids=ids, positions=positions)
    return dict(result, frame_count=len(ids), frame_ids=ids, positions=positions)


def _matched_run(start, measure, staged):
    stations = min(21, staged["frame_count"] // sweeps.EXPOSURES, staged["travel"] // 100 + 1)
    if stations % 2 == 0:
        stations -= 1
    if stations < 7:
        return dict(status="failed", best_position=None, reason="matched_budget_too_small", path=[start],
                    travel=0, frame_count=0, positions=[], frame_ids=[])
    return run_conventional(start, measure, schedule=(stations, 50), mode="best_guarded",
                            exposure_cap=staged["frame_count"], travel_cap=staged["travel"])


def _rust_direct(start, measure, fit, ident, step):
    frames = measure("coarse", grid(start, 7, step))
    return _station_receipt(sweeps.single_result(fit(dict(id=ident, start_position=start, step_size=step,
                                                         samples=sweeps.legitimate_samples(frames))),
                                                start, frames), start, 21, 600)


def _score(result, truth):
    best = result["best_position"]
    error = None if truth is None or best is None else best - truth
    classification = ("abstained" if best is None else "false_starless" if truth is None else
                      "accurate" if abs(error) <= 25 else "wrong_stellar")
    assert travel(result["path"]) == result["travel"]
    target = result["path"][0] if best is None else best
    assert target == result["path"][-1]
    assert len(result["frame_ids"]) == len(set(result["frame_ids"])) == result["frame_count"]
    fit = (result.get("fine") or result.get("coarse") or {}).get("fit") or {}
    return {k: result[k] for k in ("best_position", "reason", "path", "travel", "frame_count", "positions", "frame_ids")} | {
        "classification": classification, "error_steps": error,
        "fit_model": result.get("model") or fit.get("method"), "r_squared": result.get("r_squared") or fit.get("r_squared")}


def _staged_match(raw, archived):
    for field in ("best_position", "status", "reason", "travel", "path"):
        if raw[field] != archived[field]:
            raise ValueError(f"Current staged result diverges from the archived {field}")
    present = [frame["frame_id"] for stage in raw["requests"] for frame in stage["frames"]]
    expected = [frame for stage in archived["requests"] for frame in stage["frame_ids"]]
    if present != expected:
        raise ValueError("Current staged result diverges from archived exposures")


def _scoring_arms(start, measure, rust, ident, expected):
    staged = {}
    for name, recover, sparse in (("coarse_fine", False, False), ("coarse_recovery_fine", True, False),
                                  ("sparse_recovery", True, True)):
        raw = coarse_focus.run_search(start, measure, rust, f"{ident}:{name}", recover=recover, sparse_recovery=sparse)
        if expected:
            _staged_match(raw, expected[name])
        staged[name] = raw
    arm21 = _station_receipt(staged["coarse_fine"], start, 21, BUDGETS[21])
    arm42 = _station_receipt(staged["coarse_fine"], start, 42, BUDGETS[42])
    default63 = _station_receipt(staged["coarse_recovery_fine"], start, 63, BUDGETS[63])
    sparse63 = _station_receipt(staged["sparse_recovery"], start, 63, BUDGETS[63])
    arms = dict(rust_single_50=_rust_direct(start, measure, rust, f"{ident}:single50", 50),
                rust_single_25=_rust_direct(start, measure, rust, f"{ident}:single25", 25),
                staged_21=arm21, staged_42=arm42, staged_default_63=default63, staged_sparse_63=sparse63,
                matched_static_42=_matched_run(start, measure, arm42),
                matched_static_63=_matched_run(start, measure, sparse63))
    for schedule, cap in (("7x25", 21), ("7x50", 21), ("13x50", 42), ("17x50", 63), ("21x50", 63)):
        for mode in MODES:
            arms[f"static_{schedule}_{mode}"] = run_conventional(start, measure, schedule=schedule,
                mode=mode, exposure_cap=cap, travel_cap=BUDGETS[cap])
    for cap in BUDGETS:
        arms[f"expand_{cap}_best_guarded"] = run_conventional(start, measure, schedule="expanding",
            mode="best_guarded", exposure_cap=cap, travel_cap=BUDGETS[cap])
    return arms


def cost_and_error(rows):
    error = [r["error_steps"] for r in rows if r["error_steps"] is not None]
    costs = {f: dict(mean=mean(r[f] for r in rows), median=median(r[f] for r in rows),
                    max=max(r[f] for r in rows)) for f in ("frame_count", "travel")}
    for label, subset in (("accepted", [r for r in rows if r["best_position"] is not None]),
                          ("abstained", [r for r in rows if r["best_position"] is None])):
        costs[label] = {f: mean(r[f] for r in subset) for f in ("frame_count", "travel")} if subset else None
    return dict(total=len(rows), counts=dict(Counter(r["classification"] for r in rows)),
                abstention_reasons=dict(Counter(r["reason"] for r in rows if r["best_position"] is None)),
                absolute_error_steps=profiles.error_summary(error),
                within_12p5=sum(abs(e) <= 12.5 for e in error), within_50=sum(abs(e) <= 50 for e in error),
                costs=costs)


def paired(trials, staged, incumbent):
    transitions, difference = Counter(), []
    for row in trials:
        old, new = row["arms"][incumbent], row["arms"][staged]
        transitions[f"{old['classification']}->{new['classification']}"] += 1
        if old["error_steps"] is not None and new["error_steps"] is not None:
            difference.append(abs(new["error_steps"]) - abs(old["error_steps"]))
    return dict(transitions=dict(transitions), n_shared=len(difference), better=sum(d < 0 for d in difference),
                tied=sum(d == 0 for d in difference), worse=sum(d > 0 for d in difference),
                median_abs_error_change=median(difference) if difference else None)


def summarize(trials):
    def group(trials):
        return dict(n_stellar=sum(r["p0_true"] is not None for r in trials),
                    n_starless=sum(r["p0_true"] is None for r in trials),
                    arms={name: cost_and_error([r["arms"][name] for r in trials]) for name in trials[0]["arms"]},
                    paired={f"{a}_vs_{b}": paired(trials, a, b) for a, b in (
                        ("staged_42", "static_13x50_best_guarded"), ("staged_42", "expand_42_best_guarded"),
                        ("staged_42", "matched_static_42"), ("staged_default_63", "static_21x50_best_guarded"),
                        ("staged_sparse_63", "static_21x50_best_guarded"), ("staged_sparse_63", "expand_63_best_guarded"),
                        ("staged_sparse_63", "matched_static_63"), ("staged_sparse_63", "staged_default_63"))})
    sections = {"all": trials}
    for column in ("cohort", "field", "offset", "initial_band"):
        strata = defaultdict(list)
        for row in trials:
            strata[row[column]].append(row)
        sections.update({f"{column}:{tag}": rows for tag, rows in strata.items()})
    return {label: group(rows) for label, rows in sections.items()}


def evaluate(output, base, binary):
    lock = sweeps.read_json(output / "protocol.json")
    assert profiles.sha(Path(coarse_focus.__file__)) == lock["policy_sha256"]
    assert profiles.sha(binary) == lock["bridge_sha256"]
    cache, _ = cache_with_archives(output, base, binary, lock)
    rust = CachedRust(binary, output / "rust-fits", base, lock)
    expected = {}
    cohorts = {name: "focus" if name.endswith("focus") else "replication" for name in lock["archived_seeds"]}
    for cohort in cohorts.values():
        path = base / "ibr80-coarse-final" / cohort / "sparse-whole" / "sweeps.jsonl"
        for row in read_rows(path):
            expected[(row["seed"], row["field"], row["offset"])] = row["arms"]
    trials = []
    seed_groups = {seed: cohorts[name] for name, seeds in lock["archived_seeds"].items() for seed in seeds}
    seed_groups.update({seed: "fresh" for seed in lock["fresh_seeds"]})
    with (output / "paired-sweeps.jsonl").open("x") as stream:
        for seed, cohort in seed_groups.items():
            for label, field in sweeps.FAMILIES.items():
                def measure(stage, positions):
                    return cache.measure(label, seed, stage, positions, "whole")
                for offset in sweeps.START_OFFSETS:
                    start = profiles.START + offset
                    ident = f"trial_{len(trials):04}"
                    arms = _scoring_arms(start, measure, rust, ident, expected.get((seed, label, offset)))
                    truth = None if field.offset is None else profiles.START + field.offset
                    delta = None if truth is None else abs(start - truth)
                    band = "starless" if delta is None else "near" if delta <= 75 else "intermediate" if delta <= 175 else "far"
                    row = dict(id=ident, seed=seed, cohort=cohort, field=label, offset=offset, p0_true=truth,
                               start=start, initial_band=band, arms={name: _score(run, truth) for name, run in arms.items()})
                    trials.append(row)
                    print(json.dumps(row, sort_keys=True, allow_nan=False), file=stream, flush=True)
                if len(trials) % 28 == 0:
                    print(f"Evaluated {len(trials)} paired starts", flush=True)
    profiles.dump(output / "summary.json", dict(bridge_calls=dict(rust.counts), cache_rows=len(cache.rows),
                  trials=len(trials), archived_stage_checks=3*len(expected), strata=summarize(trials)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "evaluate"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--bridge", type=Path, required=True)
    args = parser.parse_args()
    command = prepare if args.command == "prepare" else evaluate
    command(args.output, args.base, args.bridge.resolve(strict=True))


if __name__ == "__main__":
    main()
