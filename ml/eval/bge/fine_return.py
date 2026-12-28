"""Optional image-only refinement of a proposed focus landing. Simulation only."""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from math import isfinite
from statistics import median

from . import landing_quality as photometry
from . import metrics, scan_preload
from . import traditional_focus as classic
from . import trajectory_focus as sim

STEP = 16
PROBES = (-STEP, 0, STEP)
REPEATS = 3
EXTRA = REPEATS * len(PROBES)
MARGIN = scan_preload.MARGIN
MAX_RESIDUAL = 10
MIN_BEND = 0.12
MIN_CHANGE = 2.0


@dataclass(frozen=True)
class Decision:
    steps: int
    reason: str
    tracks: int
    bend: float | None = None
    vertex: float | None = None
    agreement: float | None = None


def return_route(end, target):
    """Reach the final command on the positive flank even for a zero correction."""
    if (
        type(end) is not int
        or type(target) is not int
        or not 0 <= end <= 50000
        or not MARGIN <= target <= 50000
    ):
        raise ValueError("Invalid loaded return")
    return classic.route([end], [target - MARGIN, target])


def preflight(path, target, used, cap):
    """Admit probes only with enough travel for every result, including no update."""
    if (
        not path
        or any(type(x) is not int or not 0 <= x <= 50000 for x in path)
        or any(abs(x - y) > 500 for x, y in itertools.pairwise(path))
        or type(used) is not int
        or type(cap) is not int
        or not 0 <= used <= cap <= sim.FRAME_CAP
        or target is not None
        and (type(target) is not int or not 0 <= target <= 50000)
    ):
        raise ValueError("Invalid decision prefix")
    if target is None:
        return "declined"
    if used + EXTRA > cap:
        return "exposure_cap"
    if not max(MARGIN, MAX_RESIDUAL) + STEP <= target <= 50000 - STEP - MAX_RESIDUAL:
        return "limits"
    # Once preloaded, the probes approach monotonically. The leftmost
    # final target costs the most travel, including its own preload.
    sweep = classic.route(path, [target - STEP - MARGIN, *(target + d for d in PROBES)])
    worst = return_route(sweep[-1], target - STEP)
    if classic.travel(sweep) + classic.travel(worst) > sim.TRAVEL_CAP:
        return "travel_cap"
    return "probe"


def matched_tracks(left, center, right):
    """Keep the same compact peaks across the three observed stations."""
    if min(map(len, (left, center, right))) < photometry.MIN_TRACKS:
        return []

    def link(stars):
        pairs = metrics.match_greedy(
            [s.xy for s in stars], [s.xy for s in center], [photometry.MATCH_PX] * len(center)
        )
        return {j: stars[i] for i, j, _ in pairs}

    a, b = link(left), link(right)
    joint = [(a[j], s, b[j]) for j, s in enumerate(center) if j in a and j in b]
    if len(joint) < photometry.MIN_TRACKS:
        return []
    for triplet in joint:
        for s in triplet:
            if not all(isfinite(v) and v > 0 for v in (s.flux, s.hfr, s.area)):
                raise ValueError("Invalid stellar measurements")
    throughput = [median(t[k].flux / t[1].flux for t in joint) for k in (0, 2)]
    return [
        t
        for t in joint
        if all(
            0.65 <= (t[k].flux / t[1].flux) / scale <= 1.35
            for k, scale in zip((0, 2), throughput, strict=True)
        )
    ]


def decide(tracks, metric):
    """Fit a three-point minimum in normalized area or squared half-flux radius."""
    if metric not in ("area", "hfr"):
        raise ValueError("Unknown fine focus metric")
    n = len(tracks)
    if n < photometry.MIN_TRACKS:
        return Decision(0, "unsupported", n)

    def ratio(a, b):
        return a.area / b.area if metric == "area" else (a.hfr / b.hfr) ** 2

    samples = [(ratio(a, b), ratio(c, b)) for a, b, c in tracks]
    if not all(isfinite(x) and x > 0 for pair in samples for x in pair):
        raise ValueError("Invalid relative widths")
    left, right = (median(v) for v in zip(*samples, strict=True))
    bend = 0.5 * (left + right) - 1.0
    if bend < MIN_BEND:
        return Decision(0, "shallow", n, bend)
    vertex = STEP * (left - right) / (4 * bend)
    agreement = sum((a - b) * vertex > 0 for a, b in samples) / n
    if abs(vertex) < MIN_CHANGE:
        return Decision(0, "small", n, bend, vertex, agreement)
    if agreement < 0.75:
        return Decision(0, "split", n, bend, vertex, agreement)
    return Decision(max(-STEP, min(STEP, round(vertex))), "adjust", n, bend, vertex, agreement)
