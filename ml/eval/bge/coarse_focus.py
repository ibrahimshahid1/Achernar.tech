"""Sequential coarse-to-fine experiment with an unchanged Rust FocusAgent.

This offline planner operates only on per-frame widths. It cannot move a
focuser or read scene parameters. A failed search reports no optimum.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess


COARSE = 50
FINE = 25
RECOVERY_SHIFT = 5 * COARSE
# Mirror the development bridge's unmodified defaults. Abort on config drift.
_LIMITS = dict(sweep_radius_points=3, min_confidence_to_act=.6, min_position=0,
               max_position=50_000, max_step_single=500, max_total_travel_per_run=5000)


def _integer(value):
    return type(value) is int


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _grid(center, step):
    if not _integer(center) or not _integer(step) or step not in (COARSE, FINE):
        raise ValueError("Expected integer center and 25 or 50 step spacing")
    return [center + i * step for i in range(-3, 4)]


def _inside(position):
    return _integer(position) and _LIMITS["min_position"] <= position <= _LIMITS["max_position"]


def _valid_sample(row, positions):
    return (_integer(row["position"]) and row["position"] in positions
            and _integer(row["star_count"]) and 0 < row["star_count"] <= 2**32 - 1
            and _finite(row["hfr"]) and row["hfr"] > 0.)


def _validate_request(request):
    if set(request) != {"id", "start_position", "step_size", "samples"}:
        raise ValueError("Unexpected bridge request fields")
    positions = _grid(request["start_position"], request["step_size"])
    if not all(map(_inside, positions)) or not isinstance(request["id"], str) or not request["id"]:
        raise ValueError("Invalid focus grid or request ID")
    for row in request["samples"]:
        if set(row) != {"position", "star_count", "hfr"} or not _valid_sample(row, positions):
            raise ValueError("Invalid or off-grid sample")
    return positions


def _validate_reply(request, reply):
    positions = _validate_request(request)
    expected = dict(_LIMITS, initial_step_size=request["step_size"])
    if (reply["id"] != request["id"] or reply["config"] != expected
            or reply["positions"] != positions or reply["samples"] != len(request["samples"])):
        raise ValueError("Focus bridge changed identity, safety settings, grid or sample count")
    fit = reply["fit"]
    if reply["status"] == "failed":
        if fit is not None or reply["best_position"] is not None or reply["best_hfr"] is not None:
            raise ValueError("Failed bridge result cannot carry an optimum")
        return
    if reply["status"] != "converged" or not fit or reply["reason"] is not None:
        raise ValueError("Inconsistent bridge status")
    optimum = fit["optimal_position"]
    valid = {m["position"] for m in request["samples"]}
    if (not _finite(optimum) or not _inside(reply["best_position"])
            or math.floor(optimum + .5) != reply["best_position"]
            or len(valid) < 5 or sum(x < optimum for x in valid) < 2
            or sum(x > optimum for x in valid) < 2
            or not _finite(fit["r_squared"])
            or not _LIMITS["min_confidence_to_act"] <= fit["r_squared"] <= 1.
            or not _finite(fit["predicted_hfr"]) or fit["predicted_hfr"] <= 0.
            or fit["predicted_hfr"] != reply["best_hfr"]):
        raise ValueError("Unsupported optimum in focus bridge receipt")


class RustBridge:
    """Replay a sweep with the ignored Rust test. Preserve each input and receipt."""

    def __init__(self, binary, output_dir):
        self.binary = Path(binary).resolve(strict=True)
        self.output = Path(output_dir).resolve()
        self.output.mkdir(parents=True, exist_ok=True)

    def __call__(self, request):
        _validate_request(request)
        root = self.output / hashlib.sha256(request["id"].encode()).hexdigest()
        root.mkdir()
        manifest, response = root / "request.json", root / "response.json"
        manifest.write_text(json.dumps([request], allow_nan=False))
        env = dict(os.environ, ACHERNAR_FOCUS_EVAL_MANIFEST=str(manifest),
                   ACHERNAR_FOCUS_EVAL_OUT=str(response))
        command = [str(self.binary), "focus_eval_bridge", "--ignored", "--nocapture", "--test-threads=1"]
        with (root / "bridge.log").open("w") as log:
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=120)
        reply, = json.loads(response.read_text())
        _validate_reply(request, reply)
        return reply


def _read_frames(rows, positions, exposures, seen):
    # Each position's rows must be in exposure sequence order. Missing
    # measurements occupy their own frame IDs so repeats stay aligned.
    counts = Counter()
    frames, samples = [], []
    for row in rows:
        if set(row) != {"frame_id", "position", "star_count", "hfr"}:
            raise ValueError("Expected only frame ID, position, star count and HFR")
        key = row["frame_id"]
        pos = row["position"]
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError("Empty or reused exposure ID")
        if not _integer(pos) or pos not in positions:
            raise ValueError("Unexpected exposure position")
        if row["hfr"] is None:
            if not _integer(row["star_count"]) or row["star_count"] != 0:
                raise ValueError("Missing HFR requires zero stars")
        elif _valid_sample(row, positions):
            samples.append(dict(position=pos, hfr=row["hfr"], star_count=row["star_count"]))
        else:
            raise ValueError("Invalid measurement")
        frames.append(dict(row))
        seen.add(key)
        counts[pos] += 1
    if counts != Counter({pos: exposures for pos in positions}):
        raise ValueError("Expected exactly the declared exposures at all seven positions")
    return frames, samples


def _support(stage):
    columns = {x: [] for x in stage["positions"]}
    for sample in stage["frames"]:
        columns[sample["position"]].append(sample["hfr"])
    quorum = len(columns[stage["center"]]) // 2 + 1
    values = {}
    for x, col in columns.items():
        valid = [v for v in col if v is not None]
        if len(valid) >= quorum:
            values[x] = median(valid)
    return values, columns, quorum


def _minimum(values, center, step):
    """Repeated minimum near the candidate with observed rises on both sides."""
    if len(values) < 5:
        return False
    low = min(values.values())
    return any(y == low and abs(x - center) <= step
               and any(a < x and b > low for a, b in values.items())
               and any(a > x and b > low for a, b in values.items())
               for x, y in values.items())


def _contradicted_fine_minimum(columns, optimum):
    """A complete station beats every width at every nearest station.

    Compare to the unrounded fit. A tie requires evidence against both
    stations. Overlap, equal widths and incomplete repeats are inconclusive.
    """
    distance = min(abs(x - optimum) for x in columns)
    nearest = [col for x, col in columns.items() if abs(x - optimum) == distance]
    if any(None in col for col in nearest):
        return False
    nearest_floor = min(min(col) for col in nearest)
    return any(None not in col and max(col) < nearest_floor for col in columns.values())


def _coarse_center(stage, reply):
    values, columns, quorum = _support(stage)
    if reply["status"] == "converged":
        center = reply["best_position"]
        if _minimum(values, center, COARSE):
            return center, "rust_fit"
        return None, None
    # This is permission to spend a fresh fine sweep, never an optimum.
    if len(values) < 5:
        return None, None
    x = min(values, key=values.get)
    if list(values.values()).count(values[x]) != 1 or x-COARSE not in values or x+COARSE not in values:
        return None, None
    triples = zip(columns[x-COARSE], columns[x], columns[x+COARSE])
    if sum(None not in t and t[0] > t[1] < t[2] for t in triples) < quorum:
        return None, None
    return x, "observed_bracket"


def _recovery_center(stage, *, sparse_recovery=False):
    values, columns, quorum = _support(stage)
    # Exploration can spend one more grid on three repeated directional
    # stations alone. It never allows the agent to fit fewer stations.
    if len(values) < (3 if sparse_recovery else 5):
        return None
    for direction in (-1, 1):
        edge = stage["center"] + 3 * direction * COARSE
        points = [edge - direction * i * COARSE for i in (2, 1, 0)]
        if not all(x in values for x in points):
            continue
        far, near, end = (values[x] for x in points)
        if not (far > near > end and all(y > end for x, y in values.items() if x != edge)):
            continue
        triples = zip(*(columns[x] for x in points))
        if sum(None not in t and t[0] > t[1] > t[2] for t in triples) >= quorum:
            return stage["center"] + direction * RECOVERY_SHIFT
    return None


def _travel(path):
    return sum(abs(x - y) for x, y in zip(path, path[1:]))


def _route(path, targets, waypoint):
    """Insert a safe intermediate target only for otherwise oversized transfers."""
    route = list(path)
    for target in targets:
        if abs(route[-1] - target) > _LIMITS["max_step_single"]:
            route.append(waypoint)
        route.append(target)
    if (not all(map(_inside, route))
            or any(abs(x - y) > _LIMITS["max_step_single"] for x, y in zip(route, route[1:]))
            or _travel(route) > _LIMITS["max_total_travel_per_run"]):
        return None
    return route


def run_search(start_position, measure, bridge, run_id="search", *,
               recover=False, exposures=3, sparse_recovery=False):
    """Run the online policy, without access to focus truth or future frames.

    measure(stage, positions) returns rows with frame_id, position, star_count,
    hfr. Missing measurements are explicit (0 stars, None). Within each station
    use exposure order. Supply independent frames for every stage, even at a
    repeated coordinate. Only the delegated scorer can access scene truth.
    With recover=True the default requires five repeat-supported stations
    before considering a directional retry. The exploratory sparse_recovery
    option needs only the same three repeat-supported edge stations.
    """
    if not _inside(start_position) or not _integer(exposures) or exposures not in (2, 3):
        raise ValueError("Invalid starting position or exposure count")
    if not isinstance(run_id, str) or not run_id or type(recover) is not bool:
        raise ValueError("Invalid run ID or recovery flag")
    if type(sparse_recovery) is not bool or (sparse_recovery and not recover):
        raise ValueError("Sparse recovery requires the recovery arm")
    path = [start_position]
    seen = set()
    out = dict(id=run_id, start_position=start_position, recover=recover, exposures=exposures,
               coarse=None, recovery=None, fine=None, requests=[], decision=None,
               best_position=None, status="failed", reason=None)

    if sparse_recovery:
        out["sparse_recovery"] = True

    def sweep(stage, center, step):
        positions = _grid(center, step)
        route = _route(path, positions, center)
        # Reserve both a failure return and the longest possible in-grid
        # final transfer before requesting any images on this grid.
        if (route is None or _route(route, [start_position], center) is None
                or _route(route, [positions[0]], center) is None):
            return False
        frames, samples = _read_frames(measure(stage, positions.copy()), positions, exposures, seen)
        path[:] = route
        record = dict(stage=stage, positions=positions, center=center, step_size=step, frames=frames)
        out["requests"].append(record)
        request = dict(id=f"{run_id}:{stage}", start_position=center, step_size=step, samples=samples)
        reply = bridge(request)
        _validate_reply(request, reply)
        out[stage] = reply
        return True

    def finish(reason, best=None):
        target = start_position if best is None else best
        route = _route(path, [target], start_position) if path[-1] != target else path
        if route is None:
            raise RuntimeError("Unreserved final transfer")
        out.update(reason=reason, best_position=best, status="failed" if best is None else "converged",
                   path=route, travel=_travel(route))
        return out

    if not sweep("coarse", start_position, COARSE):
        return finish("unsafe_coarse_grid")
    center, decision = _coarse_center(out["requests"][-1], out["coarse"])
    if center is None and recover and out["coarse"]["status"] == "failed":
        shifted = _recovery_center(out["requests"][-1], sparse_recovery=sparse_recovery)
        if shifted is not None:
            if not sweep("recovery", shifted, COARSE):
                return finish("unsafe_recovery_grid")
            center, decision = _coarse_center(out["requests"][-1], out["recovery"])
    if center is None:
        return finish("no_recovery_bracket" if out["recovery"] else "no_coarse_bracket")
    out["decision"] = decision
    if not sweep("fine", center, FINE):
        return finish("unsafe_fine_grid")
    fine = out["fine"]
    if fine["status"] != "converged":
        return finish("fine_fit_failed")
    best = fine["best_position"]
    values, columns, _ = _support(out["requests"][-1])
    if abs(best - center) > COARSE or not _minimum(values, best, FINE):
        return finish("unsupported_fine_minimum")
    if _contradicted_fine_minimum(columns, fine["fit"]["optimal_position"]):
        return finish("contradicted_fine_minimum")
    return finish(None, best)
