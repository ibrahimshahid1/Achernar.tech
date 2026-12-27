"""Offline sensitivity analysis of frozen synthetic autofocus receipts.

This is a cost calculator, never a motion planner. It keeps every charged
waypoint of a completed search, including returns after refusals. Modelled
moves outside the experimental envelope remain visible and are flagged.
Neither timing nor backlash in this module is an equipment calibration.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

MAX_INCREMENT = 500
MAX_POSITION = 50_000
MAX_TRAVEL = 2_100
MAX_EXPOSURES = 63


def _distance(path):
    return sum(abs(y - x) for x, y in zip(path, path[1:]))


def _chunks(x, target):
    while x != target:
        x += max(-MAX_INCREMENT, min(MAX_INCREMENT, target - x))
        yield x


def _positive_steps(n):
    return type(n) is int and n >= 0


def _validate(receipt):
    route, ids = receipt["path"], receipt["frame_ids"]
    terminal = receipt["best_position"]
    if (not route or any(not _positive_steps(x) or x > MAX_POSITION for x in route)
            or any(abs(y - x) > MAX_INCREMENT for x, y in zip(route, route[1:]))
            or not _positive_steps(receipt["travel"])
            or _distance(route) != receipt["travel"] or receipt["travel"] > MAX_TRAVEL
            or (terminal is not None and not _positive_steps(terminal))
            or route[-1] != (route[0] if terminal is None else terminal)):
        raise ValueError("Invalid original path, travel or terminal position")
    if (not _positive_steps(receipt["frame_count"]) or not ids or len(ids) != len(set(ids))
            or len(ids) != receipt["frame_count"] or len(ids) > MAX_EXPOSURES):
        raise ValueError("Invalid exposure count or duplicate capture")


def trace(receipt, *, take_up_steps=0):
    """Model a final increasing approach on every descending command.

    Each logical target in the archived path represents a separate command,
    including a waypoint in a long transfer. Each descending command goes
    to target - take_up_steps, pauses, then returns to the target. Split
    those two legs independently at 500. Only leg ends incur settle time.
    No simultaneous firmware compensation. No clipping at the stops.

    Also check the hypothetical reserve needed to return to the start
    from each original waypoint before the terminal one. This additional
    diagnostic never changes the recorded path or its actual travel.
    """
    _validate(receipt)
    if not _positive_steps(take_up_steps) or take_up_steps > MAX_POSITION:
        raise ValueError("Invalid take-up distance")
    route = receipt["path"]
    raw = [route[0]]
    settles = []
    reserve = 0
    prefix = 0
    for x, y in zip(route, route[1:]):
        gap = x - route[0]
        down = (max(0, gap) + MAX_INCREMENT - 1) // MAX_INCREMENT
        reserve = max(reserve, prefix + abs(gap) + 2 * take_up_steps * down)
        if x == y:
            continue
        legs = [y - take_up_steps, y] if y < x and take_up_steps else [y]
        for end in legs:
            prefix += abs(end - raw[-1])
            raw.extend(_chunks(raw[-1], end))
            settles.append(len(raw) - 1)
    directions = [1 if y > x else -1 for x, y in zip(raw, raw[1:])]
    return dict(path=raw, travel=prefix, take_up_steps=take_up_steps, added=prefix-receipt["travel"],
                frame_count=receipt["frame_count"], settle_indices=settles, moves=len(raw)-1,
                reversals=sum(a != b for a, b in zip(directions, directions[1:])),
                bounds_ok=min(raw) >= 0 and max(raw) <= MAX_POSITION,
                travel_ok=prefix <= MAX_TRAVEL, return_reserve_peak=reserve,
                return_reserve_ok=reserve <= MAX_TRAVEL)


def play_offsets(path, gap):
    """Synthetic free play after outward preload, measured from each command.

    The output holds through a reversal until the gap is taken up. It lies
    in [command, command + gap]. A nonzero offset at imaging waypoints means
    the original widths cannot describe that physical scan. This diagnostic
    cannot be used to re-score the fit as if those widths had stayed fixed.
    """
    if not _positive_steps(gap) or not path:
        raise ValueError("Need a nonnegative gap and a path")
    actual = path[0]
    offsets = []
    for target in path:
        actual = min(target + gap, max(actual, target))
        offsets.append(actual - target)
    return offsets


@dataclass(frozen=True)
class Timing:
    """Serial wall-time hypothesis with an effective, constant motor rate."""
    exposure_s: float
    readout_s: float
    steps_per_s: float
    settle_s: float
    command_s: float

    def estimate(self, traced, *, compute_s):
        inputs = (self.exposure_s, self.readout_s, self.steps_per_s,
                  self.settle_s, self.command_s, compute_s)
        if (not all(math.isfinite(x) and x >= 0 for x in inputs)
                or self.steps_per_s == 0 or self.exposure_s == 0):
            raise ValueError("Invalid timing parameters")
        parts = dict(exposure=traced["frame_count"] * self.exposure_s,
                     readout=traced["frame_count"] * self.readout_s,
                     movement=traced["travel"] / self.steps_per_s,
                     commands=traced["moves"] * self.command_s,
                     settling=len(traced["settle_indices"]) * self.settle_s,
                     compute=compute_s)
        return dict(**parts, total=sum(parts.values()))
