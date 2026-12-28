"""Trace the three first readers' shared errors on the sealed development controls.

Route comparisons are exploratory and use only reader outputs, the displayed
anchors, and camera geometry. The published test labels are read only for
scoring. No proposals or labels for genuinely unlabeled pixels are exported.
"""

from __future__ import annotations

import argparse
import io
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

from ml.eval import coc_anchored_inputs as source
from ml.eval import coc_campaign as c
from ml.eval import coc_swarm as swarm
from ml.eval import coc_swarm_transfer as transfer
from ml.eval import coc_swarm_view as atlas

CLASS_NAMES = ("clear", "cloud", "obstruction")
STUDY_SHA = "de40f8937ab369c12a91519671d4b92af733402580e467f9702596dc58e9326e"
BOOTSTRAPS = 5000
CASES = (23, 29)
CASE_COUNT = 5
METRICS = (
    "controls",
    "majority_wrong",
    "complete_wrong",
    "first_unanimous",
    "shared_wrong",
    "all_wrong_with_dissent",
    "shared_wrong_after_adjudication",
    "majority_fixed",
    "majority_regressed",
    "jointly_confident",
    "jointly_confident_shared_wrong",
)
SHARED_ERROR = METRICS.index("shared_wrong")


@dataclass(frozen=True)
class Votes:
    first: tuple[np.ndarray, np.ndarray, np.ndarray]
    first_unanimous: np.ndarray
    jointly_confident: np.ndarray
    layers: dict


def votes(review):
    readings = [c.raster(review[k]) for k in swarm.READERS]
    layers = swarm.adjudicate(readings + [c.raster(swarm.resolve(review["fourth"], review))])
    a, b, third = (labels for labels, _ in readings)
    same = (a == b) & (a == third)
    return Votes((a, b, third), same, same & np.logical_and.reduce([sure for _, sure in readings]), layers)


def routes(reading, displayed, edge):
    """Evaluate fixed abstention rules. No survey data beyond displayed anchors."""
    plurality, nearest, distance = transfer.simple_rules(displayed)
    layers = reading.layers
    complete = layers["complete"]
    supported = layers["supported"]
    match = complete == nearest
    strict = layers["strict"]
    local = (distance < 64) & (edge >= 16)
    return (
        {
            "complete": complete,
            "majority": layers["majority"],
            "plurality": plurality,
            "nearest": nearest,
            "local_nearest": np.where(local, nearest, c.UNKNOWN),
            "first_unanimous": np.where(reading.first_unanimous, reading.first[0], c.UNKNOWN),
            "first_confident": np.where(reading.jointly_confident, reading.first[0], c.UNKNOWN),
            "supported": supported,
            "strict": strict,
            "matched_complete": np.where(match, complete, c.UNKNOWN),
            "supported_matched": np.where(supported == nearest, supported, c.UNKNOWN),
            "guarded_strict": np.where((strict == nearest) & local, strict, c.UNKNOWN),
        },
        nearest,
        distance,
    )


def events(reading, truth):
    """Count shared same-class failures separately from a three-way miss."""
    a, b, third = reading.first
    all_wrong = (a != truth) & (b != truth) & (third != truth)
    shared = reading.first_unanimous & all_wrong
    major = reading.layers["majority"]
    complete = reading.layers["complete"]
    return (
        np.ones_like(truth, bool),
        (major != truth),
        (complete != truth),
        reading.first_unanimous,
        shared,
        all_wrong & ~shared,
        shared & (complete != truth),
        (major != truth) & (complete == truth),
        (major == truth) & (complete != truth),
        reading.jointly_confident,
        shared & reading.jointly_confident,
    )


def dependence(truth, reading, control):
    """Within a frame and survey class, multiply first-reader class marginals.

    This is a descriptive independence benchmark at the original pixel support.
    Shared scene structure can violate it even for isolated reader sessions.
    """
    marginal = np.stack([c.agreement(truth, plane, control)[:, :3] for plane in reading.first])
    totals = marginal[0].sum(1)
    conditional = np.divide(
        marginal,
        totals[None, :, None],
        out=np.zeros_like(marginal, dtype=float),
        where=totals[None, :, None] > 0,
    )
    expected_by_class = conditional.prod(0) * totals[:, None]
    np.fill_diagonal(expected_by_class, 0)
    unanimous = np.where(reading.first_unanimous, reading.first[0], c.UNKNOWN)
    observed_by_class = c.agreement(truth, unanimous, control)[:, :3].copy()
    np.fill_diagonal(observed_by_class, 0)
    return observed_by_class.tolist(), expected_by_class.tolist()


def geom_edge(active):
    """Distance in native pixels to the excluded footprint, including image borders."""
    return distance_transform_edt(np.pad(active, 1))[1:-1, 1:-1]


def distance_bins(distance):
    return {
        "17_to_lt64": distance < 64,
        "64_to_lt128": (distance >= 64) & (distance < 128),
        "128_plus": (distance >= 128) & np.isfinite(distance),
        "no_displayed_anchor": ~np.isfinite(distance),
    }


def frame_strata(truth, control, active, displayed, nearest, distance, edge, luma, reading, geometry, rank):
    exposed = np.bincount(displayed[displayed < 3], minlength=3)
    has_same_class_anchor = np.isin(truth, np.flatnonzero(exposed))
    reference_interior = np.logical_or.reduce([swarm.interior(control & (truth == i)) for i in range(3)])
    first = reading.first[0]
    luma_p90 = np.quantile(luma[active], 0.90)
    distances = distance_bins(distance)
    edges = {"lt16": edge < 16, "16_to_lt48": (edge >= 16) & (edge < 48), "48_plus": edge >= 48}
    classes = {k: truth == i for i, k in enumerate(CLASS_NAMES)}
    return {
        "class": classes,
        "distance": distances,
        "edge": edges,
        "class_by_distance": {
            f"{k}/{b}": v & zone for k, v in classes.items() for b, zone in distances.items()
        },
        "class_by_edge": {f"{k}/{b}": v & zone for k, v in classes.items() for b, zone in edges.items()},
        "geometry": {geometry: active},
        "queue": {"pilot" if rank <= 50 else "additional": active},
        "displayed_sky": {
            "clear_and_cloud"
            if exposed[0] and exposed[1]
            else "clear_only"
            if exposed[0]
            else "cloud_only"
            if exposed[1]
            else "no_visible_sky": active,
        },
        "displayed_same_class": {"present": has_same_class_anchor, "absent": ~has_same_class_anchor},
        "nearest_and_first": {
            "no_anchor": nearest == c.UNKNOWN,
            "same_as_unanimous": (nearest == first) & reading.first_unanimous,
            "opposes_unanimous": (nearest < 3) & (nearest != first) & reading.first_unanimous,
            "first_readers_disagree": (nearest < 3) & ~reading.first_unanimous,
        },
        "frame_luma_p90": {"lt32" if luma_p90 < 32 else "32_to_lt96" if luma_p90 < 96 else "96_plus": active},
        "pixel_luma": {
            "lt32": luma < 32,
            "32_to_lt96": (luma >= 32) & (luma < 96),
            "96_to_lt224": (luma >= 96) & (luma < 224),
            "224_plus": luma >= 224,
        },
        "reference_interior": {
            "interior": reference_interior,
            "boundary_or_unmarked_neighbor": ~reference_interior,
        },
    }


def count_events(masks, cells):
    return np.array([np.count_nonzero(m & cells) for m in masks], dtype=np.int64)


def summarize_strata(frames):
    by_group = defaultdict(lambda: defaultdict(dict))
    for frame in frames:
        for dimension, strata in frame["strata"].items():
            for stratum, counts in strata.items():
                if not counts[0]:
                    continue
                group = by_group[dimension][stratum]
                episode = frame["episode"]
                group[episode] = group.get(episode, 0) + np.array(counts)
    return {
        dimension: {
            key: {
                "totals": metric_dict(sum(episodes.values())),
                "control_episodes": len(episodes),
                "episodes_with_shared_wrong": sum(int(v[SHARED_ERROR] > 0) for v in episodes.values()),
                "mean_episode_shared_wrong_rate": float(
                    np.mean([v[SHARED_ERROR] / v[0] for v in episodes.values()])
                ),
            }
            for key, episodes in strata.items()
        }
        for dimension, strata in by_group.items()
    }


def metric_dict(counts):
    return dict(zip(METRICS, [int(x) for x in counts], strict=True))


def quotient(n, d):
    return float(n / d) if d else None


def robustness(table, seed=111):
    """Episode resampling and deletion sensitivity on a numerator/denominator."""
    table = np.asarray(table, dtype=np.int64)
    c.require(
        table.ndim == 2 and table.shape[1] == 2 and np.all(table >= 0) and np.all(table[:, 0] <= table[:, 1]),
        "Invalid episode counts",
    )
    table = table[table[:, 1] > 0]
    n = len(table)
    if not n:
        return {"episodes": 0}
    rates = table[:, 0] / table[:, 1]
    total = table.sum(0)
    result = {
        "episodes": n,
        "rates_positive": int(np.count_nonzero(rates)),
        "pooled": float(total[0] / total[1]),
        "episode_mean": float(rates.mean()),
        "episode_quantiles": np.quantile(rates, [0.1, 0.5, 0.9]).tolist(),
    }
    if n > 1:
        leave_one = total - table
        result["leave_one_episode_out_pooled_range"] = [
            float(np.min(leave_one[:, 0] / leave_one[:, 1])),
            float(np.max(leave_one[:, 0] / leave_one[:, 1])),
        ]
        # Resample intact episodes, with all their frames and labeled pixels.
        counts = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=BOOTSTRAPS)
        samples = counts @ table
        result["episode_resample_pooled_95pct"] = np.quantile(
            samples[:, 0] / samples[:, 1], [0.025, 0.975]
        ).tolist()
        result["episode_resample_mean_95pct"] = np.quantile((counts @ rates) / n, [0.025, 0.975]).tolist()
    return result


def episode_analysis(frames):
    grouped = defaultdict(list)
    for frame in frames:
        grouped[frame["episode"]].append(frame)
    episodes = {}
    for key, members in sorted(grouped.items()):
        totals = np.sum([m["totals"] for m in members], axis=0)
        episodes[key] = {
            "images": len(members),
            "ranks": sorted(m["rank"] for m in members),
            "totals": metric_dict(totals),
            "shared_by_class": np.sum([m["shared_by_class"] for m in members], axis=0).tolist(),
            "expected_shared_by_class": np.sum(
                [m["expected_shared_by_class"] for m in members], axis=0
            ).tolist(),
        }
    event_rows = [r["totals"] for r in episodes.values()]
    dominant = sorted(episodes, key=lambda k: (-episodes[k]["totals"]["shared_wrong"], k))
    shared = sum(r["shared_wrong"] for r in event_rows)
    deletion = {}
    for n in (1, 3, 5, 10):
        remaining = [episodes[k]["totals"] for k in dominant[n:]]
        removed = sum(episodes[k]["totals"]["shared_wrong"] for k in dominant[:n])
        deletion[str(n)] = {
            "episodes": dominant[:n],
            "shared_error_fraction_removed": quotient(removed, shared),
            "remaining_shared_wrong_rate": quotient(
                sum(r["shared_wrong"] for r in remaining), sum(r["controls"] for r in remaining)
            ),
        }
    return {
        "episodes": episodes,
        "highest_error_episodes": dominant[:10],
        "omit_top_shared_error_episodes": deletion,
        "shared_wrong": robustness([(r["shared_wrong"], r["controls"]) for r in event_rows]),
        "shared_wrong_given_unanimity": robustness(
            [(r["shared_wrong"], r["first_unanimous"]) for r in event_rows]
        ),
        "majority_wrong": robustness([(r["majority_wrong"], r["controls"]) for r in event_rows]),
        "complete_wrong": robustness([(r["complete_wrong"], r["controls"]) for r in event_rows]),
    }


def route_analysis(frames, episode_order):
    results = {}
    for name in frames[0]["routes"]:
        summary = defaultdict(lambda: np.zeros((3, 4), dtype=np.int64))
        nearest_overlap = np.zeros((3, 4), dtype=np.int64)
        complete_overlap = np.zeros((3, 4), dtype=np.int64)
        open_total = np.zeros(3, dtype=np.int64)
        open_pixels = 0
        for frame in frames:
            outcome = frame["routes"][name]
            summary[frame["episode"]] += outcome["controls"]
            nearest_overlap += outcome["nearest_on_retained"]
            complete_overlap += outcome["complete_on_retained"]
            open_total += outcome["open"]
            open_pixels += frame["eligible"]
        tables = np.stack([summary[key] for key in episode_order])
        table = tables.sum(0)
        errors = [(int(m[:, :3].sum() - np.trace(m)), int(m[:, :3].sum())) for m in tables]
        results[name] = {
            "controls": c.scores(table),
            "wrong_fraction_on_retained": robustness(errors),
            "nearest_on_retained": c.scores(nearest_overlap),
            "complete_on_retained": c.scores(complete_overlap),
            "open_by_proposed_class": open_total.tolist(),
            "open_total": open_pixels,
            "open_coverage": quotient(open_total.sum(), open_pixels),
            "control_routed_fraction_by_class": [quotient(m[3], m.sum()) for m in table],
            "control_wrong_and_retained": sum(m[0] for m in errors),
        }
    return results


COLORS = ((49, 216, 148), (124, 162, 255), (255, 161, 66))


def paint(rgb, labels, colors=COLORS, mix=0.55):
    rendered = rgb.copy()
    for i, color in enumerate(colors):
        cells = labels == i
        rendered[cells] = (1 - mix) * rgb[cells] + mix * np.array(color)
    return Image.fromarray(rendered)


def case_image(path, rgb, prior, displayed, control, truth, reading, shared):
    """Plot exact archived RGB with post-review overlays in separate panels."""
    n = c.SIZE
    panel = Image.new("RGB", (3 * n, 2 * (n + 25) + 24), "#192323")
    prior_image = Image.open(io.BytesIO(prior)).convert("RGB")
    pictures = [
        ("Current RGB", Image.fromarray(rgb)),
        ("Earlier RGB (as shown to readers)", prior_image),
        ("Displayed survey labels", paint(rgb, displayed)),
        ("Concealed survey labels", paint(rgb, np.where(control, truth, c.UNKNOWN))),
        ("Hidden survey class on shared errors", paint(rgb, np.where(shared & control, truth, c.UNKNOWN))),
        (
            "Same pixels: three first readers' class",
            paint(rgb, np.where(shared & control, reading.first[0], c.UNKNOWN)),
        ),
    ]
    draw = ImageDraw.Draw(panel)
    for i, (title, view) in enumerate(pictures):
        y, x = divmod(i, 3)
        panel.paste(view, (n * x, (n + 25) * y))
        draw.text((n * x + 7, (n + 25) * y + n + 5), title, fill="white")
    for i, (name, color) in enumerate(zip(CLASS_NAMES, COLORS, strict=True)):
        x, y = 7 + i * 115, 2 * (n + 25) + 5
        draw.rectangle((x, y, x + 13, y + 13), fill=color)
        draw.text((x + 18, y), name.capitalize(), fill="white")
    panel.save(path)


def run(audit, history, packet, study, output):
    frozen, previous = atlas.verify_study(study, STUDY_SHA)
    reviews = swarm.reopen(packet, packet.parent / "sealed-248.json", frozen["sealed"])
    archive = c.load_json(swarm.checked(packet / "inputs.json", swarm.INPUTS))["archive"]
    c.require(set(archive) == set(reviews) and len(previous) == 248, "Different review cohort")
    output.mkdir(exist_ok=False)
    frames = []
    for n, item, row, image, prior, seconds, truth, active, allowed, hidden, fit in source.references(
        audit, history
    ):
        m = archive[n]
        ident, episode, rank = item["id"], row["episode"], int(row["rank"])
        control = hidden & (truth < 3)
        displayed = np.where(fit, truth, c.UNKNOWN)
        anchors = c.load_json(swarm.checked(packet / "readers" / "anchors" / f"{n}.json", m["anchors"]))
        c.require(
            m["key"] == item["key"]
            and m["id"] == ident
            and m["rank"] == rank
            and m["episode"] == episode
            and m["current"] == c.digest(image)
            and m["previous"] == c.digest(prior)
            and m["seconds"] == seconds
            and m["truth"] == c.digest(truth.tobytes())
            and m["geometry"] == c.digest(active.tobytes())
            and m["eligible"] == int(allowed.sum())
            and m["test"] == int(control.sum())
            and m["exposed"] == int((displayed < 3).sum())
            and anchors["labels"] == c.encode(displayed, active)
            and not np.any(control & ((displayed < 3) | allowed)),
            "Changed public reference",
        )
        reading = votes(reviews[n])
        c.require(
            all(
                c.agreement(truth, layer, control).tolist() == previous[ident]["hidden"][k]
                for k, layer in reading.layers.items()
            ),
            "Disagreement with sealed study controls",
        )
        edge = geom_edge(active)
        fields, nearest, distance = routes(reading, displayed, edge)
        c.require(np.all(distance[control] >= 17), "Exposed control labels")
        photo = Image.open(io.BytesIO(image)).convert("RGB")
        luma = np.array(photo.convert("L"))
        masks = events(reading, truth)
        strata = frame_strata(
            truth, control, active, displayed, nearest, distance, edge, luma, reading, m["geometry"], rank
        )
        observed, expected = dependence(truth, reading, control)
        frames.append(
            {
                "number": n,
                "public_id": ident,
                "rank": rank,
                "episode": episode,
                "seconds": seconds,
                "reference_class_counts": np.bincount(truth[control], minlength=3).tolist(),
                "eligible": int(allowed.sum()),
                "active": int(active.sum()),
                "geometry": m["geometry"],
                "displayed_class_counts": np.bincount(displayed[displayed < 3], minlength=3).tolist(),
                "luma_p90": float(np.quantile(luma[active], 0.90)),
                "totals": count_events(masks, control).tolist(),
                "strata": {
                    dimension: {
                        key: count_events(masks, cells & control).tolist() for key, cells in groups.items()
                    }
                    for dimension, groups in strata.items()
                },
                "shared_by_class": observed,
                "expected_shared_by_class": expected,
                "routes": {
                    k: {
                        "controls": c.agreement(truth, v, control).tolist(),
                        "open": np.bincount(v[allowed & (v < 3)], minlength=3).tolist(),
                        "nearest_on_retained": c.agreement(truth, nearest, control & (v < 3)).tolist(),
                        "complete_on_retained": c.agreement(
                            truth, fields["complete"], control & (v < 3)
                        ).tolist(),
                    }
                    for k, v in fields.items()
                },
            }
        )
    c.require(
        len(frames) == len(reviews)
        and {r["public_id"] for r in frames} == set(previous)
        and {r["rank"] for r in frames} == set(range(1, 249)),
        "Incomplete audit",
    )
    frames.sort(key=lambda r: r["rank"])
    top = sorted(frames, key=lambda r: (-r["totals"][SHARED_ERROR], r["rank"]))
    # For the ranked comparison, inspect distinct episodes so repeats cannot dominate the cases.
    representatives = {}
    for row in top:
        if row["totals"][SHARED_ERROR]:
            representatives.setdefault(row["episode"], row["rank"])
    cases = sorted({*CASES, *list(representatives.values())[:CASE_COUNT]})
    (output / "cases").mkdir()
    for n, item, row, image, prior, _, truth, _, _, hidden, fit in source.references(audit, history):
        rank = int(row["rank"])
        if rank not in cases:
            continue
        c.require(
            c.digest(image) == archive[n]["current"]
            and c.digest(prior) == archive[n]["previous"]
            and c.digest(truth.tobytes()) == archive[n]["truth"],
            "Changed case images or labels",
        )
        reading = votes(reviews[n])
        rgb = np.array(Image.open(io.BytesIO(image)).convert("RGB"))
        case_image(
            output / "cases" / f"{rank:03}.png",
            rgb,
            prior,
            np.where(fit, truth, c.UNKNOWN),
            hidden & (truth < 3),
            truth,
            reading,
            events(reading, truth)[SHARED_ERROR],
        )
    episodes = episode_analysis(frames)
    c.save(output / "frames.json", {"metrics": METRICS, "frames": frames})
    c.save(
        output / "summary.json",
        dict(
            **swarm.FLAGS,
            schema="public-sky-peer-audit-v1",
            exploratory=True,
            study=STUDY_SHA,
            sealed=frozen["sealed"],
            code=c.digest(Path(__file__).read_bytes()),
            frames=c.digest((output / "frames.json").read_bytes()),
            metrics=METRICS,
            images=len(frames),
            totals=metric_dict(np.sum([f["totals"] for f in frames], axis=0)),
            shared_by_class=np.sum([f["shared_by_class"] for f in frames], axis=0).tolist(),
            expected_shared_by_class=np.sum([f["expected_shared_by_class"] for f in frames], axis=0).tolist(),
            cases=cases,
            top_shared_wrong_frames=[f["rank"] for f in top[:10]],
            strata=summarize_strata(frames),
            routes=route_analysis(frames, sorted(episodes["episodes"])),
            **episodes,
        ),
    )
    print(c.digest((output / "summary.json").read_bytes()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("audit", "history", "packet", "study", "output"):
        cli.add_argument("--" + field, type=Path, required=True)
    run(**vars(cli.parse_args()))
