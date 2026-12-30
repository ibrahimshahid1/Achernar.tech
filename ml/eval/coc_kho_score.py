"""Join sealed KHO counts only after all three frozen runs finish."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np

from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval import coc_external as external, coc_kho as kho, coc_kho_metrics as metrics


def verify(folder, seed, n):
    path = folder / "counts.jsonl"
    receipt = json.loads((folder / "receipt.json").read_text())
    model = receipt["model"]
    if (model["seed"] != seed or model["trial"] != external.TRIALS[seed]
            or model["base"] != external.coc_e8_summary.E4_COSINE[seed]
            or receipt["images"] != n or receipt["counts"] != sha256_file(path)
            or receipt["archive"] != kho.TAR_SHA or receipt["index"] != kho.INDEX_SHA
            or receipt["code"] != sha256_file(kho.__file__)
            or receipt["common"] != sha256_file(external.__file__)
            or receipt["primary_radius"] != external.PRIMARY
            or any(receipt[k] is not False for k in ("temporal_input", "runtime_eligible", "final_test_used"))):
        raise ValueError("Unexpected inference receipt")
    return path, receipt


def combine(outputs, roster):
    """Require the same ordered, complete cohort and every radius for each model."""
    pending = set(roster)
    sizes = {key: int(disk.sum()) for key, disk in external.APERTURES.items()}
    for lines in zip(*outputs.values(), strict=True):
        rows = {key: json.loads(line) for key, line in zip(outputs, lines, strict=True)}
        name = rows[17]["id"]
        if name not in pending or any(r["id"] != name for r in rows.values()):
            raise ValueError("Unexpected KHOnet pairing")
        pending.remove(name)
        for r in rows.values():
            if set(r["apertures"]) != set(sizes):
                raise ValueError("Incomplete aperture sweep")
            for radius, view in r["apertures"].items():
                if (view["support"] != sizes[radius] or set(view["cloud"]) != {"original", "current"}
                        or any(type(n) is not int for n in [view["visible"], *view["cloud"].values()])):
                    raise ValueError("Inconsistent method counts")
        for radius in sizes:
            views = {seed: r["apertures"][radius] for seed, r in rows.items()}
            scores = external.ensemble(views)
            yield radius, dict(id=name, label=roster[name]["class_in_tar"], scores=scores), views
    if pending:
        raise ValueError("Incomplete KHOnet predictions")


def blocked_count(views):
    return sum(10 * (v["support"] - v["visible"]) > 3 * v["support"] for v in views.values())


def diagnostic(rows):
    """Simple disaggregation. Never choose a member or cutoff on these outcomes."""
    result = {}
    for stratum in metrics.STRATA:
        cohort = [r for r in rows if r["label"] in {"Cloudy"+stratum, "Clear"+stratum}]
        pairs = [r for r in cohort if None not in r["scores"].values()]
        labels = np.array([r["label"].startswith("Cloudy") for r in pairs], dtype=bool)
        entry = {"rows": len(cohort), "pairs": len(pairs)}
        for key in metrics.REFERENCE_METHODS:
            scores = np.array([r["scores"][key] for r in pairs])
            entry[key] = metrics._auc(metrics._rank_groups(scores, labels))
        result[stratum] = entry
    return result


def run(archive, predictions, out):
    if out.exists():
        raise FileExistsError(out)
    records = kho.roster(archive)
    by_radius = {key: [] for key in external.APERTURES}
    by_seed = {seed: [] for seed in external.TRIALS}
    block = {label: Counter() for label in sorted(metrics.LABELS)}
    receipts = {}
    with ExitStack() as stack:
        streams = {}
        for seed in external.TRIALS:
            source, receipts[seed] = verify(predictions / str(seed), seed, len(records))
            streams[seed] = stack.enter_context(source.open())
        for radius, row, views in combine(streams, records):
            by_radius[radius].append(row)
            if radius == str(external.PRIMARY):
                block[row["label"]][blocked_count(views)] += 1
                for seed, view in views.items():
                    scores = {k: n/view["visible"] if view["visible"] else None for k, n in view["cloud"].items()}
                    by_seed[seed].append({**row, "scores": scores})
    primary = by_radius[str(external.PRIMARY)]
    years = sorted({r["id"][9:13] for r in primary})
    result = dict(archive=kho.TAR_SHA, index=kho.INDEX_SHA, excluded=sorted(kho.SKIP),
                  counts=len(records), primary_radius=external.PRIMARY, receipts=receipts,
                  diagnostics_only=True, runtime_eligible=False, final_test_used=False,
                  summary=metrics.summarize(primary), over_30pct_blocked_seed_histogram=block,
                  by_seed={s: diagnostic(rows) for s, rows in by_seed.items()},
                  by_year={y: diagnostic([r for r in primary if r["id"][9:13] == y]) for y in years},
                  by_radius={rad: diagnostic(rows) for rad, rows in by_radius.items()},
                  code=sha256_file(__file__), metrics=sha256_file(metrics.__file__))
    write_json(out, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "predictions", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(**vars(parser.parse_args()))
