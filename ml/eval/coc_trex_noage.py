"""Private TREx replay of an age-independent temporal head on authenticated pairs."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import torch

from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval import coc_external as external, coc_sky_report as sky, coc_trex as trex
from ml.eval import coc_trex_blockers as blockers, coc_trex_matched as matched
from ml.eval import coc_trex_replay as replay, coc_trex_timing as timing
from ml.train import coc_temporal as temporal

AGE_PROBES = (3, *timing.ANCHORS, 1200, temporal.MAX_AGE)


def read_inputs(pilot, matched_pilot, timing_receipt, matched_receipt, frozen_replay):
    timed = blockers.read_receipt(timing_receipt, blockers.TIMING_RECEIPT)
    extended = blockers.read_receipt(matched_receipt, blockers.MATCHED_RECEIPT)
    frozen = blockers.read_receipt(frozen_replay, timing.TREX_REFERENCE)
    manifest = extended["sources"]["matched_manifest"]
    provenance = blockers.read_receipt(matched_pilot / "provenance.json", blockers.MATCHED_PROVENANCE)
    records = blockers.read_receipt(pilot / "manifest.json", trex.PILOT)
    extra_records = blockers.read_receipt(matched_pilot / "manifest.json", manifest)
    if (any(doc["runtime_eligible"] or doc["final_test_used"] for doc in (timed, extended, frozen))
            or frozen["code"] != sha256_file(replay.__file__)
            or frozen["common"] != sha256_file(external.__file__)
            or extended["sources"]["code"] != sha256_file(matched.__file__)
            or extended["models"] != frozen["models"]
            or timed["inputs"]["models"] != frozen["models"]
            or provenance["manifest_sha256"] != manifest
            or matched.verify_prior(pilot, provenance, extra_records) != extended["verified_old_frames"]
            or any(sha256_file(source.__file__) != digest for source, digest in blockers.FROZEN_SOURCES.items())):
        raise ValueError("Frozen replay sources or shared capture payloads changed")

    authenticated = blockers.source_rows(timed, extended, frozen, records, extra_records)
    schedules = replay.schedule(records)
    frames, capture_index = replay.captures(pilot, records)
    additional, additional_index = replay.captures(matched_pilot, extra_records)
    frames.update(additional)
    capture_index.update(additional_index)

    rows, archived = {}, {}
    for spacing, candidates in authenticated.items():
        archived[spacing] = {row["id"]: row for row in candidates}
        plan = schedules["immediate"] if spacing == 3 else {
            row["id"]: row["previous_id"] for row in candidates
        }
        rows[spacing] = replay.examine(plan, frames, capture_index)
        for row in rows[spacing]:
            if row["previous_id"] is None:
                continue
            expected = archived[spacing][row["id"]]
            if any(row[key] != expected[key] for key in ("previous_id", "age", "content", "camera")):
                raise ValueError(f"Could not verify the frozen history decision for {row['id']}")
    return rows, frames, timed, extended, frozen


def age_check(head, features, elapsed, other_elapsed=None):
    """Change only the elapsed feature, testing exact equality over every output logit."""
    result = head(features)
    probes = set(AGE_PROBES) - {elapsed}
    if other_elapsed is not None and other_elapsed != elapsed:
        probes.add(other_elapsed)
    counterfactual = features.clone()
    for age in sorted(probes):
        counterfactual[..., -1] = age / temporal.MAX_AGE
        if not torch.equal(head(counterfactual), result):
            raise ValueError(f"Age-independent head changed logits at {elapsed} versus {age} seconds")
    return result.movedim(-1, 0), len(probes)


def compare_pixels(left, right, visible):
    left_margin, right_margin = left[1] - left[0], right[1] - right[0]
    return dict(max_abs_logit_delta=float((left - right).abs().max()),
                aperture_visible_pixels=int(visible.sum()),
                cloud_class_changes=int((((left_margin > 0) != (right_margin > 0)) & visible).sum()))


def availability(row, spacing, support):
    """Only an actual, contemporaneous slot can change the offline routed estimate."""
    gates = {}
    for radius in timing.RADII:
        count = timing.supported_episodes(row["age"], support, radius) if row["age"] is not None else 0
        route = timing.route(row["previous_id"], row["content"], count)
        gates[radius] = dict(fit_episodes=count, frozen_content_and_age_route=route,
                             diagnostic_route=route if spacing == 3 else "retrospective_probe_only")
    return gates


def check_frozen_counts(actual, expected):
    return (all(actual[key] == expected[key] for key in ("visible", "support"))
            and all(actual["cloud"].get(arm) == expected["cloud"].get(arm)
                    for arm in ("original", "current", "temporal")))


def fraction_delta(pairs):
    changes = [(left - right) * 100 for left, right in pairs if left is not None and right is not None]
    return dict(signed_pp=timing.describe(changes), absolute_pp=timing.describe([abs(v) for v in changes]),
                changed=sum(v != 0 for v in changes))


def summarize(rows):
    paired = [r for r in rows if r["previous_id"] is not None]
    effects = [comparison for r in paired for comparison in r["real_vs_duplicate"].values()]
    return dict(
        frames=len(rows), authenticated_pairs=len(paired), content=dict(Counter(r["content"] for r in rows)),
        real_age_seconds=timing.describe([r["age"] for r in paired]),
        exact_full_logit_age_comparisons=sum(sum(r["equal_age_logit_checks"].values()) for r in paired),
        diagnostic_routes={radius: dict(Counter(r["fallback"][radius]["diagnostic_route"] for r in rows))
                           for radius in timing.RADII},
        fit_supported_pairs={radius: sum(r["fallback"][radius]["fit_episodes"] >= timing.MIN_EPISODES
                                         for r in paired) for radius in timing.RADII},
        noage_minus_current=fraction_delta((r["scores"]["noage"], r["scores"]["current"]) for r in paired),
        noage_minus_retrained_clock=fraction_delta(
            (r["scores"]["noage"], r["scores"]["retrained_clock"]) for r in paired),
        retrained_clock_minus_frozen=fraction_delta(
            (r["scores"]["retrained_clock"], r["scores"]["temporal"]) for r in paired),
        retrained_clock_changed_seed_pair_counts=sum(
            counts["cloud"]["retrained_clock"] != counts["cloud"]["temporal"]
            for row in paired for counts in row["seeds"].values()
        ),
        weighted_temporal_minus_current=fraction_delta(
            (r["scores"]["temporal"], r["scores"]["current"]) for r in paired),
        real_vs_duplicate=dict(seed_pair_comparisons=len(effects),
                               changed_logits=sum(v["max_abs_logit_delta"] > 0 for v in effects),
                               changed_visible_class=sum(v["cloud_class_changes"] > 0 for v in effects),
                               cloud_fraction=fraction_delta(
                                   (r["scores"]["noage"], r["scores"]["noage_duplicate"]) for r in paired)),
    )


def summarize_matched(rows, reference, matched_pixels):
    pairs = [{r["id"]: r["scores"] for r in rows[spacing]} for spacing in matched.OFFSETS]
    near, far = pairs
    metrics = [v for cam in matched_pixels.values() for v in cam.values()]
    clock_effects = {}
    for name, left, right, a, b in (
        ("real_1200_minus_real_336", far, near, "retrained_clock", "retrained_clock"),
        ("age_change_on_336_pixels", near, near, "retrained_clock_swapped_age", "retrained_clock"),
        ("age_change_on_1200_pixels", far, far, "retrained_clock", "retrained_clock_swapped_age"),
        ("pixel_change_at_336_age", far, near, "retrained_clock_swapped_age", "retrained_clock"),
        ("pixel_change_at_1200_age", far, near, "retrained_clock", "retrained_clock_swapped_age"),
    ):
        clock_effects[name] = fraction_delta((left[target][a], right[target][b]) for target in near)
    return dict(
        same_targets=len(near),
        noage_1200_minus_336=fraction_delta((far[name]["noage"], near[name]["noage"]) for name in near),
        noage_changed_logit_seed_targets=sum(v["max_abs_logit_delta"] > 0 for v in metrics),
        noage_changed_visible_class_seed_targets=sum(v["cloud_class_changes"] > 0 for v in metrics),
        retrained_clock=clock_effects,
        weighted_temporal=reference["aggregate"]["common_score_changes"],
    )


@torch.inference_mode()
def run(pilot, matched_pilot, timing_receipt, matched_receipt, frozen_replay, legacy, fit,
        registered, noage_runs, out):
    from ml.train import coc_noage

    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rows, frames, timed, extended, frozen = read_inputs(
        pilot, matched_pilot, timing_receipt, matched_receipt, frozen_replay)
    support, _ = timing.fit_support(fit, legacy / "ibr94-source" / "manifest.json", registered)
    old = {3: {r["id"]: r for r in frozen["rows"]["immediate"]},
           1200: {r["id"]: r for r in frozen["rows"]["lag1200_probe"]}}
    timed_now = {r["id"]: r for r in timed["rows"]["immediate"]}
    both = {r["id"]: r for r in extended["rows"]}
    apert = torch.from_numpy(external.APERTURES[str(external.PRIMARY)])
    needed = set()
    for spacing, roster in rows.items():
        for row in roster:
            row.update(fallback=availability(row, spacing, support), equal_age_logit_checks={},
                       real_vs_duplicate={})
            needed.update(name for name in (row["id"], row["previous_id"]) if name is not None)

    checkpoints, matched_pixels = {}, {name: {} for name in both}
    for seed in external.TRIALS:
        model, heads, identity = external.load(legacy, seed)
        if identity not in frozen["models"]:
            raise ValueError("Unexpected legacy temporal model")
        folder = noage_runs / str(seed) / "full"
        noage = coc_noage.load(folder, seed)
        clock = coc_noage.load(folder, seed, arm="clock")
        checkpoints[seed] = {name: sha256_file(folder / name) for name in ("heads.pt", "receipt.json")}
        logits = {}
        for name in sorted(needed):
            base, current = external.current(model, heads, frames[name].rgb[None])
            logits[name] = base[0], current[0]
        matched_near = {}
        for spacing, roster in rows.items():
            for row in roster:
                name, prior = row["id"], row["previous_id"]
                now, (base, current) = frames[name], logits[name]
                views = dict(current=current)
                if prior is not None:
                    age = row["age"]
                    args = (heads["weighted_temporal"], now.rgb, base, frames[prior].rgb, logits[prior][0])
                    views["temporal"] = replay.probe(*args, age)
                    views["retrained_clock"] = replay.probe(clock, *args[1:], age)
                    other = both[name]["pairs"][str(1200 if spacing == 336 else 336)]["age"] if spacing != 3 else None
                    if other is not None:
                        views["temporal_swapped_age"] = replay.probe(*args, other)
                        views["retrained_clock_swapped_age"] = replay.probe(clock, *args[1:], other)
                    features = timing.pair_features(now, frames[prior], logits, age)
                    candidate, checks = age_check(noage, features, age, other)
                    row["equal_age_logit_checks"][seed] = checks
                    duplicate = noage(timing.pair_features(now, now, logits, age)).movedim(-1, 0)
                    views.update(noage=candidate, noage_duplicate=duplicate)
                    visible = apert & (base[2] <= torch.maximum(base[0], base[1]))
                    row["real_vs_duplicate"][seed] = compare_pixels(candidate, duplicate, visible)
                    if spacing == 336:
                        matched_near[name] = candidate
                    elif spacing == 1200:
                        matched_pixels[name][seed] = compare_pixels(candidate, matched_near[name], visible)
                counts = external.counts(base, **views)[str(external.PRIMARY)]
                # 336 s retained only an ensemble receipt, but shares the exact target and counts of
                # the base and current models with the 1200 s per-seed archive.
                expected = old[3 if spacing == 3 else 1200][name]["seeds"][str(seed)]
                if spacing == 336:
                    expected = dict(expected, cloud={k: expected["cloud"][k] for k in ("original", "current")})
                    actual = dict(counts, cloud={k: counts["cloud"][k] for k in ("original", "current")})
                else:
                    actual = counts
                if not check_frozen_counts(actual, expected):
                    raise ValueError(f"Frozen counts changed at {spacing} s, {name}, seed {seed}")
                row["seeds"][seed] = counts
        print("TREx no-age", seed, len(logits), flush=True)

    for spacing, roster in rows.items():
        for row in roster:
            name = row["id"]
            row["scores"] = external.ensemble(row["seeds"])
            for radius, gate in row["fallback"].items():
                arm = "noage" if gate["diagnostic_route"] == "paired" else "current"
                gate["cloud_fraction"] = row["scores"][arm]
                if spacing == 3:
                    control = timed_now[name][f"within_{radius}_seconds"]
                    if (gate["fit_episodes"], gate["diagnostic_route"], row["scores"]["current"]) != (
                            control["episodes"], control["route"], timed_now[name]["scores"]["current"]):
                        raise ValueError("Offline timing route changed")
                    if arm == "current" and gate["cloud_fraction"] != control["estimate"]:
                        raise ValueError("Offline current-only fallback changed")
                elif gate["fit_episodes"] != both[name]["pairs"][str(spacing)]["support_episodes"][str(radius)]:
                    raise ValueError("Matched real-age fitting support changed")
            if spacing != 3:
                expected = both[name]["scores"]
                other = 1200 if spacing == 336 else 336
                same = (("original", "original"), ("current", "current"), ("temporal", f"real_{spacing}"),
                        ("temporal_swapped_age", f"{spacing}_pixels_at_{other}_age"))
                if any(row["scores"][arm] != expected[archived] for arm, archived in same):
                    raise ValueError(f"Frozen matched ensemble changed for {name} at {spacing} s")

    stations = sorted(matched.STATIONS)
    write_json(out, dict(
        offline_only=True, runtime_eligible=False, labels_used=False, final_test_used=False,
        report=sky.report(None), mask_radius=external.PRIMARY,
        scope="Cloud fractions and pixel changes are unlabeled sensitivity diagnostics. Only real timestamps "
              "and frozen image and age checks determine offline routing. Both long lags are retrospective.",
        reference=dict(per_seed_rows={"immediate": 240, "lag1200": 60},
                       matched_ensemble_rows=60, inputs={
                           path.name: sha256_file(path) for path in (timing_receipt, matched_receipt, frozen_replay)
                       }, matched_manifest=extended["sources"]["matched_manifest"], pilot_manifest=trex.PILOT,
                       models=frozen["models"]),
        noage=dict(code=sha256_file(coc_noage.__file__), checkpoints=checkpoints, sweeps_seconds=AGE_PROBES),
        replay_code=sha256_file(__file__),
        summary={spacing: dict(all=summarize(roster), stations={
            station: summarize([r for r in roster if r["camera"] == station]) for station in stations
        }) for spacing, roster in rows.items()},
        matched=summarize_matched(rows, extended, matched_pixels),
        matched_pixel_changes=matched_pixels, rows=rows,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("pilot", "matched_pilot", "timing_receipt", "matched_receipt", "frozen_replay", "legacy",
                "fit", "registered", "noage_runs", "out"):
        parser.add_argument("--" + key.replace("_", "-"), type=Path, required=True)
    run(**vars(parser.parse_args()))
