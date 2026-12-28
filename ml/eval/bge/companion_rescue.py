"""Select a conservative offline rescue for an inconclusive station change."""

from __future__ import annotations

from dataclasses import dataclass

from . import companions
from . import pupil_photometry as legacy
from .pupil_search import change

AGREEMENT_PX = 0.75


@dataclass(frozen=True)
class Selection:
    catalogues: tuple[list[dict], list[dict]]
    votes: tuple[list[dict], list[dict]]
    reason: str
    supporting_pairs: int
    measured_pairs: int


def _supporting_pairs(repaired, voting, shift):
    """Count distinct fitted doublets whose two components agree."""
    index = [{(q["x"], q["y"]): q["hfr_px"] for q in station} for station in voting]
    measured, supporting = 0, 0
    for event in repaired.pairs:
        if event["decision"] != "accepted":
            continue
        fit = [
            [lookup.get((x, y)) for x, y, _ in centers]
            for lookup, centers in zip(index, event["measured_centers"], strict=True)
        ]
        measured += 1
        if all(
            a is not None and b is not None and abs((b - a) - shift) <= AGREEMENT_PX
            for a, b in zip(*fit, strict=True)
        ):
            supporting += 1
    return supporting, measured


def select(first, second, repaired=None):
    """Retain the published estimate unless measured evidence supports a rescue."""
    exposures = first, second
    original = tuple(e.supplemented() for e in exposures)
    published = tuple(
        legacy.paired_widths(rows, e.joint)
        for rows, e in zip(original, exposures, strict=True)
    )
    baseline = change(*published)
    if baseline["reason"] == "small_change":
        return Selection(published, published, "published_small_change", 0, 0)

    repaired = companions.compare(first, second) if repaired is None else repaired
    votes = repaired.votes(strict=True)
    candidate = change(*votes)["shift_px"]
    if candidate is None:
        return Selection(published, published, "no_forced_change", 0, 0)
    estimate = baseline["shift_px"]
    if estimate is not None and abs(estimate - candidate) <= AGREEMENT_PX:
        return Selection(published, published, "estimates_agree", 0, 0)

    support, measured = _supporting_pairs(repaired, votes, candidate)
    reference = change(*original)["shift_px"]
    if reference is not None and abs(reference - candidate) > AGREEMENT_PX:
        return Selection(published, published, "conventional_disagreement", support, measured)
    minimum = 3 if reference is not None else 5
    if support < minimum or 4 * support < 3 * measured:
        return Selection(published, published, "weak_pair_support", support, measured)
    if estimate is not None and (reference is None or estimate * candidate < 0):
        return Selection(published, published, "unconfirmed_replacement", support, measured)
    reason = "rescued_missing_estimate" if estimate is None else "replaced_disagreement"
    return Selection(repaired.catalogues, votes, reason, support, measured)
