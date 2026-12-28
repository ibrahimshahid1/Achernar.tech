"""Localize missing-companion failures using synthetic truth coordinates."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from math import log
from pathlib import Path

from . import companion_photometry as photo
from . import companion_study as study
from . import profile_sweeps as io
from . import python_methods as pm


def _seen(rows):
    return {p["id"] for p in rows["measurements"] if p["center_px"] <= 1.5}


def _exercise(frames, primary, companion):
    fits = []
    width_good = center_good = flux_good = True
    for frame in frames:
        stars = [frame.sources[i] for i in (primary, companion)]
        centers = [(star.x, star.y, star.psf["r_out_px"]) for star in stars]
        bad = pm.variant_unusable_mask(frame.image, frame.masks)
        fit = photo._fit_pair(frame.image, bad, photo.image_noise(frame.image, bad), centers, recenter=False)
        fits.append(fit)
        if fit.profiles is not None:
            for star, profile in zip(stars, fit.profiles, strict=True):
                width_good &= abs(profile.hfr_px / star.hfr_true_px - 1.0) <= 0.10
                flux_good &= abs(profile.flux_adu / star.flux_rendered - 1.0) <= 0.10
            center_good &= all(center == original for center, original in zip(fit.centers, centers, strict=True))
    if fit_reasons := [f.reason for f in fits if f.reason is not None]:
        return dict(status="unsupported_known_geometry", fit_reasons=fit_reasons)
    before, after = [f.profiles for f in fits]
    ratios = [b.flux_adu / a.flux_adu for a, b in zip(before, after, strict=True)]
    stable = abs(log(ratios[0] / ratios[1])) <= log(1.30) and max(abs(log(r)) for r in ratios) <= log(1.45)
    assert center_good
    return dict(status="measured_known_geometry", accurate_widths=width_good, accurate_fluxes=flux_good,
                stable_flux=stable)


def diagnose(study_dir, output):
    """Check whether the photometry would work given the missing positions.

    Truth positions and radii are deliberately supplied to this diagnostic.
    These results are a conditional feasibility check, never policy votes.
    """
    hashes = json.loads((study_dir / "hashes.json").read_text())
    for name, expected in hashes.items():
        if io.sha(study_dir / name) != expected:
            raise ValueError(f"Study artifact changed: {name}")
    protocol = json.loads((study_dir / "protocol.json").read_text())
    if protocol["draw"] not in ("design", "repeat") or not protocol["research_only"]:
        raise ValueError("Expected a new development study")
    counters = defaultdict(Counter)
    for line in (study_dir / "cases.jsonl").open():
        row = json.loads(line)
        if row["kind"] != "doublet" or row["ratio"] <= 0 or row["distance"] > 1.8:
            continue
        stage = row["contrasts"]["growth"]["methods"]
        before, after = [_seen(f) for f in stage["supplemented"]["image_quality"]]
        revisions = [_seen(f) for f in stage["forced"]["image_quality"]]
        missing = [
            odd for odd in range(1, 12, 2)
            if odd - 1 in before and odd - 1 in after and odd not in before and odd not in after
        ]
        if not missing:
            continue
        key = {name: row[name] for name in ("seed", "index", "radius", "ratio", "distance")}
        trio = list(study.images(**key, varied=protocol["draw"] == "repeat"))
        if [f.input_hashes() for f in trio] != row["inputs"]:
            raise ValueError("Regenerated study inputs changed")
        totals = counters[row["ratio"]]
        for secondary in missing:
            totals["missing_at_both"] += 1
            totals["forced_at_both"] += int(all(secondary in detected for detected in revisions))
            record = _exercise((trio[0], trio[2]), secondary - 1, secondary)
            totals[record["status"]] += 1
            if "fit_reasons" in record:
                totals.update(f"failed:{reason}" for reason in record["fit_reasons"])
            else:
                totals["accurate_widths"] += int(record["accurate_widths"])
                totals["accurate_fluxes"] += int(record["accurate_fluxes"])
                totals["stable_flux"] += int(record["stable_flux"])
                totals["accurate_and_stable"] += int(
                    record["accurate_widths"] and record["accurate_fluxes"] and record["stable_flux"]
                )
    io.dump(output, dict(
        research_only=True, uses_truth_geometry=True, cases_sha256=hashes["cases.jsonl"],
        counts={str(ratio): dict(counts) for ratio, counts in counters.items()},
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study_dir", type=Path)
    parser.add_argument("output", type=Path)
    diagnose(**vars(parser.parse_args()))
