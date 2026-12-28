"""Image-based final focus correction on a single loaded forward approach."""

from __future__ import annotations

import itertools
from math import isfinite
from statistics import median

from . import fine_return as fine

PROBES = (-24, -15, -6)
SPACING = PROBES[1] - PROBES[0]
REPEATS = fine.REPEATS
EXTRA = REPEATS * len(PROBES)
MAX_ADVANCE = fine.STEP
MIN_BEND = fine.MIN_BEND * (SPACING / fine.STEP) ** 2
MIN_AGREEMENT = 0.75
MAX_DRIFT = 4
MAX_EFFECTIVE_BIAS = fine.MAX_RESIDUAL + MAX_DRIFT


def preload(path, target):
    first = target + PROBES[0]
    # The frozen prefix is already loaded in the increasing direction.
    return fine.classic.route(path, [first - fine.MARGIN]) if path[-1] > first else list(path)


def preflight(path, target, used, cap):
    """Reserve the full sweep, the furthest possible delivery and all reads."""
    if (
        not path
        or any(type(x) is not int or not 0 <= x <= 50000 for x in path)
        or any(abs(x - y) > 500 for x, y in itertools.pairwise(path))
        or type(used) is not int
        or type(cap) is not int
        or not 0 <= used <= cap <= fine.sim.FRAME_CAP
        or target is not None
        and (type(target) is not int or not 0 <= target <= 50000)
    ):
        raise ValueError("Invalid decision prefix")
    if target is None:
        return "declined"
    if used + EXTRA > cap:
        return "exposure_cap"
    if (
        not max(fine.MARGIN, MAX_EFFECTIVE_BIAS) - PROBES[0]
        <= target
        <= 50000 - MAX_ADVANCE - MAX_EFFECTIVE_BIAS
    ):
        return "limits"
    path = fine.classic.route(preload(path, target), [*(target + d for d in PROBES), target + MAX_ADVANCE])
    if fine.classic.travel(path) > fine.sim.TRAVEL_CAP:
        return "travel_cap"
    return "probe"


def _vertex(left, right, bend):
    return PROBES[1] + SPACING * (left - right) / (4.0 * bend)


def decide(tracks, metric):
    """Fit a guarded three-station minimum with an attainable command bound."""
    if metric not in ("area", "hfr"):
        raise ValueError("Unknown fine focus metric")
    count = len(tracks)
    if count < fine.photometry.MIN_TRACKS:
        return fine.Decision(0, "unsupported", count)

    def ratio(a, b):
        return a.area / b.area if metric == "area" else (a.hfr / b.hfr) ** 2

    samples = [(ratio(a, b), ratio(c, b)) for a, b, c in tracks]
    if not all(isfinite(value) and value > 0.0 for pair in samples for value in pair):
        raise ValueError("Invalid measured widths")
    left, right = (median(values) for values in zip(*samples, strict=True))
    bend = 0.5 * (left + right) - 1.0
    if bend < MIN_BEND:
        return fine.Decision(0, "shallow", count, bend)
    vertex = _vertex(left, right, bend)
    step = max(PROBES[-1], min(MAX_ADVANCE, round(vertex)))
    if abs(step) < fine.MIN_CHANGE:
        return fine.Decision(0, "small", count, bend, vertex)

    votes = 0
    for a, b in samples:
        curvature = 0.5 * (a + b) - 1.0
        if curvature >= MIN_BEND:
            optimum = _vertex(a, b, curvature)
            votes += abs(step - optimum) < abs(optimum)
    agreement = votes / count
    if agreement < MIN_AGREEMENT:
        return fine.Decision(0, "split", count, bend, vertex, agreement)
    return fine.Decision(step, "stop" if step == PROBES[-1] else "adjust", count, bend, vertex, agreement)


def effective(command, target, bias, drift):
    """Simulate a residual ramp beginning after the last observed station."""
    if drift not in (-1, 0, 1) or not -fine.MAX_RESIDUAL <= bias <= fine.MAX_RESIDUAL:
        raise ValueError("Unsupported residual scenario")
    remaining = max(0, command - (target + PROBES[-1]))
    # One step per three commanded steps, up to four. Every policy in this
    # stress sees the same position-dependent ramp after crossing this point.
    displacement = bias + drift * min(MAX_DRIFT, remaining // 3)
    if not 0 <= command + displacement <= 50000:
        raise ValueError("Out-of-range effective focus")
    return command + displacement
