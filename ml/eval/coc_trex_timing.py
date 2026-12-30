"""Probe frozen age effects and a causal offline timing gate with fit metadata only."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median

import torch

from ml.coc.calibration_split import calibration_split
from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval import coc_external as external, coc_trex as trex, coc_trex_replay as replay
from ml.eval.coc_e4 import SPLIT_SHA
from ml.eval.coc_history import MANIFEST_SHA, encode
from ml.train import coc_temporal as temporal

REGISTERED = "d162a3e07533fe81ca54709f1dd7819829c1c110bc1a2e6a074418fe7c21282d"
TREX_REFERENCE = "46a51707db5ebc396edbe3e20a9311774fed209709ef39bd28d3bcbbc2c18f89"
# Observed extrema, the isolated 97 s pair, and the two common archive cadences.
ANCHORS = (6, 97, 336, 1204, 1211)
RADII = (trex.CADENCE_SECONDS, 5 * trex.CADENCE_SECONDS)
MIN_EPISODES = 2


def supported_episodes(age, support, radius, excluded=None):
    """Count distinct fitting episodes near the requested real elapsed time."""
    if not isfinite(age) or not 0 < age <= temporal.MAX_AGE:
        return 0
    return len({group for seconds, group in support
                if group != excluded and abs(seconds - age) <= radius})


def route(previous, content, count):
    """An unavailable slot or veto immediately selects the current-only diagnostic."""
    if previous is None:
        return "missing_contiguous_slot"
    if content != "paired":
        return content
    return "paired" if count >= MIN_EPISODES else "underrepresented_age"


def fit_support(fit, manifest, registered):
    split = calibration_split(fit)
    if sha256(encode(split)).hexdigest() != SPLIT_SHA:
        raise ValueError("Unexpected fitting split")
    history = json.loads(trex.checked(manifest, MANIFEST_SHA))
    reference = json.loads(trex.checked(registered, REGISTERED))
    if reference["final_test_used"] or not reference["dev_only"]:
        raise ValueError("Expected registered development replay")
    groups = {}
    for line in (fit / "records.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["split"] == "train" and row["split_group"] in split["episodes"]["fit"]:
            groups[row["sample_id"]] = row["split_group"]
    roster = set(split["samples"]["fit"])
    registered_rows = {}
    for row in reference["frames"]:
        name = row["name"]
        if name not in roster or groups[name] != row["group"]:
            raise ValueError("Replay extends beyond the fitting roster")
        age = history[name]["seconds"] if history[name] else 0
        value = (age, row["group"], row["history"])
        if age != row["age"] or registered_rows.setdefault(name, value) != value:
            raise ValueError("Mismatched registered replay metadata")
    if registered_rows.keys() != roster or len(roster) != 645:
        raise ValueError("Incomplete fitting roster")
    support = [(age, group) for age, group, _ in registered_rows.values() if age]
    return support, registered_rows


def summarize_development(registered, support):
    summary = dict(frames=len(registered), has_predecessor=len(support),
                   history_checks=dict(Counter(status for _, _, status in registered.values())),
                   age_histogram=dict(sorted(Counter(age for age, _ in support).items())))
    for radius in RADII:
        totals = Counter()
        for age, group, status in registered.values():
            retained = supported_episodes(age, support, radius, excluded=group) >= MIN_EPISODES
            totals["supported_predecessors"] += retained
            totals["supported_verified_pairs"] += retained and status == "paired"
        summary[f"within_{radius}_seconds_excluding_query_episode"] = dict(totals)
    return summary


def pair_features(now, previous, logits, age):
    return temporal.features(now.rgb[None], logits[now.identifier][0][None], previous.rgb[None],
                             logits[previous.identifier][0][None], now.rgb.new_tensor([age]))[0].movedim(0, -1)


def age_sweep(head, pixels, age, ages):
    """Vary only the final feature, holding pixel and upstream logit inputs fixed."""
    normalized = head.normalize(pixels)
    first, _, last = head.layers
    hidden = first(normalized)
    if not torch.equal(pixels[..., -1], torch.full_like(pixels[..., -1], age) / temporal.MAX_AGE):
        raise ValueError("Baseline age does not match the frozen feature plane")
    for new_age in ages:
        elapsed = pixels.new_tensor(new_age) / temporal.MAX_AGE
        normalized[..., -1] = (elapsed - head.mean[-1]) / head.scale[-1]
        shifted = first(normalized)
        flips = (shifted > 0) != (hidden > 0)
        logits = pixels[..., :3] + last(shifted.relu())
        yield logits.movedim(-1, 0), flips


def summarize_shift(reference, counterfactual, flips, visible):
    old, new = reference[1] - reference[0], counterfactual[1] - counterfactual[0]
    delta = (new - old)[visible]
    if not delta.numel():
        return None
    return dict(median_margin_delta=float(delta.median()),
                median_absolute_margin_delta=float(delta.abs().median()),
                visible_pixels_with_relu_change=float(flips[visible].any(-1).float().mean()),
                visible_pixel_class_flip=float(((old > 0) != (new > 0))[visible].float().mean()))


def describe(values):
    if not values:
        return None
    return dict(n=len(values), min=min(values), median=median(values), max=max(values))


def summarize_anchors(rows):
    summary = {}
    for age in ANCHORS:
        key = f"age_{age}"
        scores = [(r["scores"][key] - r["scores"]["temporal"]) * 100 for r in rows
                  if None not in r["scores"].values()]
        shifts = [v[key] for r in rows for v in r["mechanism"].values() if v[key] is not None]
        summary[age] = dict(signed_cloud_delta_pp=describe(scores),
                            absolute_cloud_delta_pp=describe([abs(x) for x in scores]))
        if shifts:
            summary[age].update({k: describe([x[k] for x in shifts]) for k in shifts[0]})
    return summary


def summarize_trex(rows):
    immediate = [r for r in rows if r["age"] is not None]
    result = dict(frames=len(rows), has_predecessor=len(immediate),
                  content_checks=dict(Counter(r["content"] for r in rows)),
                  elapsed_seconds=describe([r["age"] for r in immediate]),
                  nearest_seen_fit_age_distance_seconds=describe([r["nearest_fit_age"] for r in immediate]))
    for radius in RADII:
        key = f"within_{radius}_seconds"
        result[key] = dict(
            supported_predecessors=sum(r[key]["episodes"] >= MIN_EPISODES for r in immediate),
            routes=dict(Counter(r[key]["route"] for r in rows)),
            estimates_differing_from_current=sum(r[key]["estimate"] != r["scores"]["current"] for r in rows))
    result["fixed_pixel_age_sweep"] = summarize_anchors(immediate)
    return result


@torch.inference_mode()
def run(pilot, legacy, fit, registered, reference, out):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    support, development = fit_support(fit, legacy / "ibr94-source" / "manifest.json", registered)
    records = json.loads(trex.checked(pilot / "manifest.json", trex.PILOT))
    plans = replay.schedule(records)
    frames, index = replay.captures(pilot, records)
    ref = json.loads(trex.checked(reference, TREX_REFERENCE))
    if (ref["manifest"] != trex.PILOT or ref["code"] != sha256_file(replay.__file__)
            or ref["common"] != sha256_file(external.__file__) or ref["final_test_used"]):
        raise ValueError("Unexpected frozen replay")
    normal = replay.examine(plans["immediate"], frames, index)
    lag = replay.examine(plans["lag1200_probe"], frames, index)
    # Lag rows are evidence about the isolated age intervention only.
    # Only the ordinary acquisition stream enters the timing candidate.
    arms = {"immediate": normal, "lag1200_probe": lag}
    reference_rows = {k: {r["id"]: r for r in ref["rows"][k]} for k in arms}
    for key, rows in arms.items():
        if set(reference_rows[key]) != {r["id"] for r in rows}:
            raise ValueError("Unexpected TREx roster")
        for row in rows:
            expected = reference_rows[key][row["id"]]
            fields = ("previous_id", "camera", "content", "age")
            if any(row[k] != expected[k] for k in fields):
                raise ValueError("TREx timing roster changed")
            row["mechanism"] = {}

    aperture = torch.from_numpy(external.APERTURES[str(external.PRIMARY)])
    model_ages = {}
    for seed in external.TRIALS:
        model, heads, identity = external.load(legacy, seed)
        if identity not in ref["models"]:
            raise ValueError("Unexpected frozen model")
        head = heads["weighted_temporal"]
        mean = float(head.mean[-1]) * temporal.MAX_AGE
        scale = float(head.scale[-1]) * temporal.MAX_AGE
        model_ages[seed] = dict(mean_seconds=mean, scale_seconds=scale,
                                standardized_at={age: (age-mean)/scale for age in (3, *ANCHORS)})
        logits = {}
        for name, now in frames.items():
            original, corrected = external.current(model, heads, now.rgb[None])
            logits[name] = original[0], corrected[0]
        for rows in arms.values():
            for row in rows:
                now, previous = frames[row["id"]], frames.get(row["previous_id"])
                base, current = logits[row["id"]]
                alternatives = dict(current=current)
                if previous is not None:
                    age = row["age"]
                    values = pair_features(now, previous, logits, age)
                    timed = head(values).movedim(-1, 0)
                    alternatives["temporal"] = timed
                    visible = aperture & (base[2] <= torch.maximum(base[0], base[1]))
                    shifts = {}
                    for anchor, (scores, flips) in zip(ANCHORS, age_sweep(head, values, age, ANCHORS), strict=True):
                        name = f"age_{anchor}"
                        alternatives[name] = scores
                        shifts[name] = summarize_shift(timed, scores, flips, visible)
                    row["mechanism"][seed] = shifts
                row["seeds"][seed] = external.counts(base, **alternatives)[str(external.PRIMARY)]
        print("TREx timing", seed, len(logits), flush=True)

    for key, rows in arms.items():
        for row in rows:
            row["scores"] = external.ensemble(row.pop("seeds"))
            expected = reference_rows[key][row["id"]]["scores"]
            for name in ("original", "current", "temporal"):
                if row["scores"].get(name) != expected[name]:
                    raise ValueError("Failed to reproduce TREx scores before changing age")
            if key != "immediate":
                continue
            age = row["age"]
            row["nearest_fit_age"] = min(abs(age-seconds) for seconds, _ in support) if age else None
            for radius in RADII:
                episodes = supported_episodes(age, support, radius) if age is not None else 0
                status = route(row["previous_id"], row["content"], episodes)
                arm = "temporal" if status == "paired" else "current"
                row[f"within_{radius}_seconds"] = dict(episodes=episodes, route=status,
                                                        estimate=row["scores"].get(arm))
    stations = {row["camera"] for row in normal}
    fitted = summarize_development(development, support)
    probes = [r for r in lag if r["age"] is not None]
    write_json(out, dict(
        runtime_eligible=False, final_test_used=False, labels_used=False,
        report=ref["report"],
        candidate="Causal adjacent slot, existing content checks and fit-age support, else frozen current-only",
        minimum_fit_episodes=MIN_EPISODES, age_support_radius_seconds=RADII, head_age_standardization=model_ages,
        fit=fitted,
        trex=dict(all=summarize_trex(normal), stations={
            station: summarize_trex([r for r in normal if r["camera"] == station]) for station in sorted(stations)
        }),
        lag_probe=dict(runtime_eligible=False, candidates=len(probes),
                       elapsed_seconds=describe([r["age"] for r in probes]),
                       content_checks=dict(Counter(r["content"] for r in probes)),
                       fixed_pixel_age_sweep=summarize_anchors(probes),
                       supported_predecessors={radius: sum(
                           supported_episodes(r["age"], support, radius) >= MIN_EPISODES for r in probes
                       ) for radius in RADII}),
        inputs=dict(code=sha256_file(__file__), trex_manifest=trex.PILOT, trex_reference=TREX_REFERENCE,
                    registered=REGISTERED, fit_split=SPLIT_SHA, predecessor_manifest=MANIFEST_SHA,
                    models=ref["models"]),
        rows=arms
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pilot", "legacy", "fit", "registered", "reference", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
