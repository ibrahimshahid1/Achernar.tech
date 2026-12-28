"""Hold the width measurements fixed and compare two direction rules."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Rule:
    deadband_px: float
    agreement_px: float


PRACTICAL = Rule(0.20, 0.30)
LEGACY = Rule(1.0, 0.75)
RULES = {"practical": PRACTICAL, "legacy": LEGACY}


def sign(value, deadband):
    if abs(value) < deadband:
        return "hold"
    return "growth" if value > 0 else "shrinkage"


def decide(changes, rule):
    """Apply the existing median and three-quarter support structure."""
    if len(changes) < 3:
        return "blocked_insufficient", None, []
    estimate = float(np.median(changes))
    agreeing = np.flatnonzero(np.abs(np.asarray(changes) - estimate) <= rule.agreement_px).tolist()
    if len(agreeing) < 3 or len(agreeing) * 4 < len(changes) * 3:
        return "blocked_disagreement", estimate, agreeing
    return sign(estimate, rule.deadband_px), estimate, agreeing


def score(decision, agreeing_verified, expected, stationary):
    """Score direction after estimation using the independent optical truth."""
    if decision.startswith("blocked"):
        return "blocked"
    if decision == "hold":
        if expected is None:
            return "unverified_hold"
        return "correct_hold" if expected == "hold" else "miss_in_deadband"
    if not agreeing_verified or expected is None:
        return "unverified_move"
    if expected == "hold":
        return "false_move_stationary" if stationary else "false_move_neutral"
    return "correct_move" if decision == expected else "wrong_direction"
