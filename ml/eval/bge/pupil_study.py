"""Development study of large hollow pupils and bright ring impostors.

No live detections are added. Report before-gate hypotheses separately and
compare accepted shapes to the original synthetic truth after detection.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from . import metrics as mt
from . import noise_challenge as nc
from . import profile_sweeps
from . import pupil_search as pupil
from . import python_methods as pm
from . import scenarios as sc
from . import smooth_study as st


def trials(replicate=False):
    shift = 500 if replicate else 0
    for s in range(1726438821 + shift, 1726438831 + shift):
        for f in sc.mesh_study_fields(s):
            for k, v in st.changed_illumination(f):
                if k in ("glow", "flat"):
                    yield ("mesh_" + k + "_" + f.id.split("_")[-1]), v
        for k, ob, vane, coma in [
            ("newtonian", (0.25, 0.35), True, False),
            ("comatic", (0.25, 0.35), False, True),
            ("filled", None, False, False),
        ]:
            for v in sc._donut_set(
                "dev_large_" + k,
                "Broad simulated pupils",
                s,
                sc.SPLIT_DEV,
                4,
                r_range=(17.0, 47.0),
                obstruction_range=ob,
                vanes=[4, 3, 4, 4] if vane else None,
                comatic=coma,
            ).frames:
                yield k, v
        for k in ("crowded_field", "extended_emission", "moffat_stars", "curved_bowl"):
            yield "compact", sc.build_scenario(k, s)
    for k, method in [
        ("ridge", sc._ridge_stress_frames),
        ("thin", sc._thin_ridge_frames),
        ("masked", sc._masked_crossing_frames),
    ]:
        for v in method(1726438861 + shift, "diag_" + k):
            yield k + ("_blank" if not v.sources else "_stars"), v
    for s in (1726438911, 1726438913, 1726438917):
        for p, _, _, v in nc.cases(s + shift):
            if p == "blank":
                yield "sky_negative", v
    # Explicitly ambiguous non-stellar rings. Clone signal, not the identity or class.
    for s in range(1726438931 + shift, 1726438936 + shift):
        scene = sc.mesh_study_fields(s)[-2]
        for tag, sign, n in [
            ("one_shell", 1, 1),
            ("two_shells", 1, 2),
            ("three_shells", 1, 3),
            ("dust", -1, 3),
        ]:
            src, _ = sc.add_stars(
                scene.image.shape, [(q.x, q.y, q.flux, q.psf) for q in scene.sources[5 : 5 + n]]
            )
            bg = (scene.background + sign * src).astype(np.float32)
            yield (
                tag,
                replace(
                    scene,
                    image=(scene.image - scene.source_image + sign * src).astype(np.float32),
                    background=bg,
                    source_image=np.zeros_like(bg),
                    sources=[],
                ),
            )


def audit(f, stars):
    true = [q.to_json() for q in f.sources if q.kind == "star"]
    pairs = mt.match_greedy(
        [(v["x"], v["y"]) for v in stars],
        [(q["x"], q["y"]) for q in true],
        [mt.truth_match_radius(q) for q in true],
    )
    metrics = [
        (i, j, float(r), stars[i]["hfr_px"] / true[j]["hfr_true_px"] - 1)
        for i, j, r in pairs
        if true[j]["hfr_true_px"]
    ]
    return {
        "n": len(stars),
        "matched": len(pairs),
        "ids": [j for i, j, r in pairs],
        "miss": len(stars) - len(pairs),
        "width": metrics,
    }


def analyze(k, f):
    if f.metadata.get("split", "dev") != "dev":
        raise ValueError("Development frames only")
    start = perf_counter()
    p, n = pupil.detect(f.image, pm.variant_unusable_mask(f.image, f.masks))
    dt = perf_counter() - start
    res = {
        "group": k,
        "name": f.id,
        "seed": f.metadata.get("seed"),
        "width": f.width,
        "height": f.height,
        "inputs": f.input_hashes(),
        "elapsed": dt,
        "pre_field": n,
        "raw": p,
        "proposed": audit(f, p),
        "truth": len([q for q in f.sources if q.kind == "star"]),
    }
    if k.startswith(("mesh", "newtonian", "comatic", "filled")):
        _, _, _, v, _ = st.detection_trial(f, 64, refit_noise=True)
        res["existing"] = audit(f, v["measurement"]["accepted"] or [])
    return res


def summarize(rows):
    def score(sub, k):
        err = [abs(y[3]) for x in sub for y in x[k]["width"]]
        counts = {key: sum(x[k][key] for x in sub) for key in ("n", "matched", "miss")}
        return dict(
            **counts,
            fields=sum(x[k]["matched"] >= 3 for x in sub),
            bad=sum(x[k]["miss"] > 0 for x in sub),
            within10=sum(e <= 0.10 for e in err),
            median=np.median(err) if err else None,
            p95=np.quantile(err, 0.95) if err else None,
        )

    results = {}
    for k in sorted({x["group"] for x in rows}):
        sub = [x for x in rows if x["group"] == k]
        r = {
            "frames": len(sub),
            "truth": sum(x["truth"] for x in sub),
            "pre_field": sum(x["pre_field"] for x in sub),
            "proposed": score(sub, "proposed"),
            "median_ms": np.median([x["elapsed"] for x in sub]) * 1000,
        }
        if all("existing" in x for x in sub):
            r["existing"] = score(sub, "existing")
            r["additional"] = sum(len(set(x["proposed"]["ids"]) - set(x["existing"]["ids"])) for x in sub)
        results[k] = r
    return results


def compare_stations(seed):
    """Pair independent read noise, brightness, seeing and a subpixel pointing change.

    Every field uses the same underlying positions, scales and camera gradient
    for all arms. A fixed bright shell mimics the pupil without responding to
    focus. An expanding shell is a deliberate non-identifiable control.
    """
    rng = np.random.default_rng([seed, 414])
    width, height = 600, 480
    radius = rng.uniform(22.0, 40.0)
    angle = rng.uniform(0.0, np.pi / 2.0)
    shift = rng.uniform(-0.65, 0.65, 2)
    seeing = rng.uniform(1.0, 1.8, 2)
    centers = sc.place_uniform(rng, 7, width, height, margin=75, min_sep=110.0)
    flux = rng.uniform(270000.0, 760000.0, len(centers))
    throughput = rng.uniform(0.70, 1.0)
    sky = sc._sloped_sky(width, height, 0.18, 0.10)

    def render(r, epoch, shell=False):
        profile = sc._pupil_psf(
            r, 0.30, float(seeing[epoch]), 0 if shell else 4, 0.0 if shell else 0.01, angle
        )
        stars = [
            (x + shift[0] * epoch, y + shift[1] * epoch, float(f * throughput**epoch), profile)
            for (x, y), f in zip(centers, flux, strict=True)
        ]
        field = sc._v2_frame(
            "dev-pupil-step",
            "Synthetic large pupil pair",
            seed,
            epoch,
            sc.SPLIT_DEV,
            "dev-pupil-step",
            stars,
            {},
            width,
            height,
            sky=sky,
        )
        detections, _ = pupil.detect(field.image, pm.variant_unusable_mask(field.image, field.masks))
        return detections, field.input_hashes()

    for shell, changes in (
        (False, [("shrink", -4.0), ("grow", 4.0), ("same", 0.0)]),
        (True, [("static_shell", 0.0), ("moving_shell", 4.0)]),
    ):
        first, initial = render(radius, 0, shell)
        for name, delta in changes:
            second, final = render(radius + delta, 1, shell)
            decision = pupil.change(first, second)
            estimate = decision["shift_px"]
            status = (
                "declined"
                if estimate is None
                else "correct"
                if not shell and delta * estimate > 0
                else "false"
            )
            yield {
                "seed": seed,
                "group": name,
                "first": initial,
                "second": final,
                "first_count": len(first),
                "second_count": len(second),
                "decision": decision,
                "status": status,
            }


def run(out, *, replicate=False):
    out.mkdir(exist_ok=False, parents=True)
    modules = (pupil, mt, sc, pm, st, nc, profile_sweeps, st.sky_support)
    paths = [Path(__file__), *[Path(m.__file__) for m in modules], Path(__file__).with_name("smooth_sky.py")]

    def hashes():
        return {p.name: profile_sweeps.sha(p) for p in paths}

    start = 1726439451 if replicate else 1726439251
    protocol = {
        "dev_only": True,
        "runtime_eligible": False,
        "replicate": replicate,
        "sources": hashes(),
        "station_seeds": list(range(start, start + 20)),
    }
    profile_sweeps.dump(out / "protocol.json", protocol)
    rows = []
    with (out / "rows.jsonl").open("x") as stream:
        for k, frame in trials(replicate):
            row = analyze(k, frame)
            rows.append(row)
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)
    totals = {}
    with (out / "pairs.jsonl").open("x") as stream:
        for seed in protocol["station_seeds"]:
            for pair in compare_stations(seed):
                totals.setdefault(pair["group"], Counter())[pair["status"]] += 1
                print(json.dumps(pair, allow_nan=False), file=stream, flush=True)
    if hashes() != protocol["sources"]:
        raise ValueError("Sources changed during pupil study")
    summary = {
        "results": summarize(rows),
        "transitions": totals,
        "rows": profile_sweeps.sha(out / "rows.jsonl"),
        "pairs": profile_sweeps.sha(out / "pairs.jsonl"),
        "protocol": profile_sweeps.sha(out / "protocol.json"),
    }
    profile_sweeps.dump(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--replicate", action="store_true")
    results = run(**vars(cli.parse_args()))
    print(results["transitions"])
