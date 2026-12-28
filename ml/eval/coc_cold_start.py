"""Replay registered report decisions and remove history before cold inference."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ml.eval import coc_campaign as campaign
from ml.eval import coc_cold_start_bounds as bounds
from ml.eval import coc_e8 as e8
from ml.eval import coc_release_audit as audit
from ml.eval import coc_replay as replay
from ml.eval import coc_reviewed_sky as guarded
from ml.eval import coc_risk_inputs as inputs
from ml.eval import coc_sensor_texture as texture
from ml.eval import coc_sky_replay as protected
from ml.eval import coc_sky_report as sky
from ml.eval import coc_swarm as swarm
from ml.train import coc_folds as folds

SCREEN_SHA = "b9b2bbb6365933f50ba7c2e83dbccd3db2aa7c009bd17eca9f9e1008e8defcb5"
REPLAY_SHA = "d162a3e07533fe81ca54709f1dd7819829c1c110bc1a2e6a074418fe7c21282d"
VETO_SHA = "cac3d03b80f3e9214a005cae7b071644f62fd10574a04ac920ec41384d784592"
DESIGN_SHA = "4daa728eb4488204119b71c29ad2002c1b7e36de0d28ed49da078a4b5ec1b2ee"
COLD_ARMS = ("cold_existing", "cold_appearance_cut")


def decision_bits(report, view):
    estimate = report["estimate"]
    fraction = None
    if estimate is not None:
        campaign.require(
            view is not None
            and view["visible"] > 0
            and estimate == view["cloud"] / view["visible"]
            and not report["abstain"],
            "Invalid cloud estimate",
        )
        fraction = [view["cloud"], view["visible"]]
    screen = report["screen"]
    warnings = []
    if screen is not None:
        if screen["score"] > screen["cutoff"]:
            warnings.append(screen["model"])
        warnings.extend(k for k, v in screen.get("warnings", {}).items() if v["review"])
    return {"estimate_counts": fraction, "abstain": report["abstain"], "active_warnings": warnings}


def registered_decisions(frames, screen, protected_veto, joined):
    """Replay frozen registered guard, then match every historical admit bit."""
    spec = {(v["seed"], v["fold"]): v for v in screen["fits"]}
    expected = audit.index(protected_veto["rows"])
    proof = audit.index(joined)
    campaign.require(frames.keys() == expected.keys() == proof.keys(), "Different protected call roster")
    result = {}
    for key, frame in frames.items():
        view = frame["camera"]
        decision = guarded.decision(
            view,
            screen["features"].get(frame["name"]),
            frame["history"],
            spec[frame["seed"], frame["fold"]],
            preserve_warnings=True,
        )
        tested = decision_bits(decision, view)
        name = frame["name"]
        campaign.require(
            (tested["estimate_counts"] is not None) == ("screen" in expected[key]["admit"])
            and (frame["group"], frame["history"], proof[key]["gate"])
            == (expected[key]["group"], expected[key]["history"], expected[key]["gate"])
            and sky.report(view) == frame["report"],
            f"Failed registered policy replay for {name}",
        )
        result[key] = tested
    accepted = {key for key, row in result.items() if row["estimate_counts"] is not None}
    campaign.require(
        len(accepted) == 653 and len({name for _, name in accepted}) == 303,
        "Unexpected registered report count",
    )
    return result, spec


def check_camera(cold, registered, name):
    """Cold start must preserve original obstruction and the current reference."""
    campaign.require((cold is None) == (registered["camera"] is None), f"Camera support changed for {name}")
    if cold is None:
        return
    original = registered["camera"]
    campaign.require(
        all(cold[k] == original[k] for k in ("support", "blocked", "visible", "current_cloud"))
        and cold["different"] in (0, None)
        and cold["cloud"] == cold["current_cloud"],
        f"Obstruction or current estimate changed for {name}",
    )
    if original["rgb_features"] is not None:
        campaign.require(
            np.allclose(cold["rgb_features"], original["rgb_features"], rtol=0.0, atol=1.0e-7),
            f"RGB review features changed for {name}",
        )
    else:
        campaign.require(cold["rgb_features"] is None, f"RGB features appeared for {name}")
    if registered["history"] != "paired":
        campaign.require(
            all(cold[key] == original[key] for key in cold if key != "rgb_features"),
            f"Previous current-only camera evidence changed for {name}",
        )


def cold_decisions(now, roi, view, spec, protected_features):
    """Run both frozen current-only gates with no predecessor or link."""
    present = None
    if view is not None and sky.report(view)["abstain"] != ["obstruction"]:
        present = texture.image_features(now, None, None, roi)
        campaign.require(
            present["status"] == "missing"
            and present["persistence"] is None
            and np.allclose(present["appearance"], protected_features["appearance"], rtol=0.0, atol=1.0e-7),
            f"Unexpected cold appearance for {now.identifier}",
        )
    appearance = dict(spec, cuts={**spec["cuts"], "persistence": spec["cuts"]["appearance"]})
    result = {
        k: decision_bits(guarded.decision(view, present, "missing", s, preserve_warnings=True), view)
        for k, s in zip(COLD_ARMS, (spec, appearance), strict=True)
    }
    for decision in result.values():
        campaign.require(
            not {"suspected_repeat", "history_disagreement", "unavailable_review_model"}.intersection(
                decision["abstain"]
            ),
            "Unexpected cold history or unavailable warning",
        )
    holding = result["cold_existing"]
    # Add only the policy's missing-history reason. Preserve other reasons
    # for auditing which independent gate would already have held it.
    result["hold_on_missing"] = dict(
        holding, estimate_counts=None, abstain=[*holding["abstain"], "hold_missing_history"]
    )
    return result


@torch.inference_mode()
def infer_fold(human, runs, seed, fold, assignments, masks, frames, screen, frozen, proof):
    split = folds.partition(human, fold)
    model, _, checkpoint = e8.fold_model(runs, split, seed)
    folder = runs / "cv" / f"{seed}-{fold}"
    trial, heads = replay.load_controls(folder, seed, fold, checkpoint, ("weighted_current",))
    campaign.require(
        frozen["trials"][f"{seed}-{fold}"] == replay.sha256_file(folder / "trial.json"),
        "Wrong protected current head",
    )
    data = folds.dataset(human, split["evaluation"])
    rows, offset = [], 0
    for batch in DataLoader(data, batch_size=16, shuffle=False):
        rgb = batch["image"]
        # No historical payload, metadata, logits or history side channel
        # participates. The frozen non-temporal head has a zero-age input.
        original = model(rgb)
        single = sky.current_only(heads["weighted_current"], rgb, original)
        campaign.require(single is not None, "Failed current-only head")
        for i, name in enumerate(batch["sample_id"]):
            key = seed, name
            record = data.records[offset + i]
            prior = frames[key]
            episode = record["split_group"]
            shape = assignments[name]
            campaign.require(
                name == record["sample_id"] == trial["frames"][offset + i]["name"]
                and prior["fold"] == fold
                and episode == prior["group"],
                "Incorrect cold evaluation fold",
            )
            now, _, _ = protected.metadata(name, rgb[i], None, None, shape)
            roi = sky.CameraMask(protected.CAMERA, shape, masks[shape]) if shape else None
            status = sky.verified_reason(now, None, None, None)
            labels, trace = sky.summarize(now, roi, original[i], None, status, single[i])
            campaign.require(
                status == trace["history"] == "missing" and trace["method"] == "current",
                "Cold frame used unexpected model or history",
            )
            check_camera(trace["camera"], prior, name)
            keep, survey = e8.native_truth(human, record)
            fixed = replay.checked_counts(
                replay.native_scores(original, i, keep), survey, prior["counts"]["original"]
            )
            chosen = labels[keep].numpy()
            confusion = np.bincount(3 * survey + chosen, minlength=9).tolist()
            # The older ungated research head backed off to RGB at age zero.
            # The registered operational guard still used matched current-only
            # inference there, so compare with its confusion matrix instead.
            expected = "routed_weighted_current" if prior["age"] else "guarded"
            campaign.require(
                np.array_equal(chosen == 2, fixed) and confusion == prior["counts"][expected],
                f"Native obstruction or current-only decisions changed for {name}",
            )
            spec = screen["fits_by_fold"][seed, fold]
            current = cold_decisions(now, roi, trace["camera"], spec, screen["features"].get(name))
            outcome = proof[key]
            rows.append(
                {
                    "name": name,
                    "seed": seed,
                    "fold": fold,
                    "episode": episode,
                    "original_history": prior["history"],
                    "gate": outcome["gate"],
                    "counts": outcome["counts"],
                    "support": outcome["support"],
                    "current": trace["camera"],
                    "outcomes": current,
                }
            )
        offset += len(batch["sample_id"])
    campaign.require(offset == len(data) == len(trial["frames"]), "Incomplete cold replay")
    return rows


def summarize(rows):
    grouped = {
        "all": rows,
        "originally_paired": [r for r in rows if r["original_history"] == "paired"],
        "suspected_repeat": [r for r in rows if r["original_history"] in guarded.REPEATS],
        "already_missing": [r for r in rows if r["original_history"] == "missing"],
        "other_history_rejections": [
            r for r in rows if r["original_history"] not in ("paired", "missing", *guarded.REPEATS)
        ],
    }
    grouped.update(
        {
            h: [r for r in rows if r["original_history"] == h]
            for h in sorted({r["original_history"] for r in rows})
        }
    )
    return {
        name: {
            **bounds.describe_policies(subset),
            "high_reasons": {
                k: dict(
                    Counter(r for x in subset if x["gate"] == "high" for r in x["outcomes"][k]["abstain"])
                )
                for k in bounds.POLICIES
            },
            "high_review_sources": {
                k: dict(
                    Counter(
                        r for x in subset if x["gate"] == "high" for r in x["outcomes"][k]["active_warnings"]
                    )
                )
                for k in bounds.POLICIES
            },
        }
        for name, subset in grouped.items()
    }


def run(human, runs, database, screen_path, replay_path, veto_path, design, output):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    swarm.checked(design, DESIGN_SHA)
    screen = campaign.load_json(swarm.checked(screen_path, SCREEN_SHA))
    history = campaign.load_json(swarm.checked(replay_path, REPLAY_SHA))
    veto = campaign.load_json(swarm.checked(veto_path, VETO_SHA))
    catalog, plan = folds.roster(human)
    campaign.require(folds.fingerprint(plan) == e8.PLAN_SHA, "Wrong cold development plan")
    names = {r["sample_id"] for r in catalog}
    frames = audit.index(history["frames"])
    campaign.require(
        set(frames) == {(seed, name) for seed in folds.SEEDS for name in names},
        "Non-fit exposures in protected replay",
    )
    # This registered audit indexes CV rows only and never calls
    # e8.validate_assets. Geometry lookup also accepts only the fit IDs.
    joined = audit.join(runs, history, screen)
    registered, specs = registered_decisions(frames, screen, veto, joined)
    evidence = audit.index(joined)
    assignments, masks = inputs.geometry(database, dict.fromkeys(sorted(names)))
    original_masks = audit.controls(runs, history, screen)
    campaign.require(
        all(assignments[name] == ref["mask"] for (_, name), (_, ref, _) in original_masks.items()),
        "Changed registered footprint",
    )
    screen = dict(screen, fits_by_fold=specs)
    output.mkdir(exist_ok=False)
    rows = []
    for seed in folds.SEEDS:
        for fold in range(folds.FOLDS):
            rows.extend(
                infer_fold(human, runs, seed, fold, assignments, masks, frames, screen, history, evidence)
            )
            print(f"Verified cold seed {seed}, fold {fold}", flush=True)
    campaign.require(len(rows) == len(evidence) == len(audit.index(rows)), "Incomplete cold population")
    for r in rows:
        r["outcomes"]["registered"] = registered[r["seed"], r["name"]]
    report = summarize(rows)
    ref = report["all"]["policies"]["registered"]
    expected = veto["reports"]["screen"]
    campaign.require(
        (ref["calls"], ref["images"], ref["certain_bad"], ref["certain_good"], ref["bounds"]["wrong"])
        == (
            expected["reports"],
            expected["images"],
            expected["certain_bad"],
            expected["certain_good"],
            expected["possible_bad"],
        ),
        "Registered shared-truth report changed",
    )
    campaign.save(output / "rows.json", rows)
    sources = {
        Path(m.__file__).name: replay.sha256_file(Path(m.__file__))
        for m in (bounds, guarded, sky, texture, audit)
    }
    sources[Path(__file__).name] = replay.sha256_file(Path(__file__))
    campaign.save(
        output / "summary.json",
        dict(
            **swarm.FLAGS,
            design=DESIGN_SHA,
            registered={"texture": SCREEN_SHA, "replay": REPLAY_SHA, "veto": VETO_SHA},
            cohort=folds.fingerprint(sorted(names)),
            plan=e8.PLAN_SHA,
            geometry=folds.fingerprint(assignments),
            source=sources,
            verified_calls=len(rows),
            verified_fit_images=len(names),
            rows=replay.sha256_file(output / "rows.json"),
            strata=report,
        ),
    )
    print(replay.sha256_file(output / "summary.json"), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("human", "runs", "database", "screen-path", "replay-path", "veto-path", "design", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
