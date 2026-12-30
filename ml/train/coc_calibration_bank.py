"""Development-only, episode-disjoint score banks for bounded cloud calibration."""
from __future__ import annotations

from dataclasses import asdict
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ml.data_pipeline.public_common import sha256_file, write_json
from ml.eval import coc_e8 as e8, coc_transfer_correction as transfer, coc_trex as evidence
from ml.train import coc_folds as folds, coc_nested as nested, coc_residual as residual
from ml.train import coc_transfer_correction as correction


DEVELOPMENT = {
    17: "9fe5b64b3a789761cdfbc2bdd04d456be4d679ee738eddb7a54ea9dc72a11666",
    18: "8a49f1a7491279892d705d0f7b3672f9527ae6e2cb727aac98bf543059b988cc",
    19: "8bc44c15aeb856ecff7730083e853f88eaf9e9c48e02566869c4117801854e9a",
}


def baseline(root, seed):
    path = root / "recheck" / "transfer" / str(seed)
    study = json.loads(evidence.checked(path / "development.json", DEVELOPMENT[seed]))
    if (study["seed"] != seed or study["split"] != folds.SPLIT_SHA or study["plan"] != e8.PLAN_SHA
            or study["sources"] != transfer.sources()
            or sha256_file(path / "development.jsonl") != study["counts"]
            or any(study[k] != v for k, v in transfer.FLAGS.items())):
        raise ValueError("Unexpected bounded correction provenance")
    return study


def margin(head, x):
    """Apply the same bounded change to RGB-visible scores as Correction.predict."""
    return x[:, 0] + correction.basis(x, head.limits) @ np.asarray(head.coefficients)


def pack(rows, path):
    names, groups, scores, labels = zip(*rows, strict=True)
    if len(names) != len(set(names)) or path.exists():
        raise ValueError("Duplicate calibration entries or output")
    sizes = [len(z) for z in scores]
    if not all(y.shape == z.shape == (n,) for y, z, n in zip(labels, scores, sizes, strict=True)):
        raise ValueError("Mismatched sample arrays")
    with path.open("xb") as f:
        np.savez(f, names=names, groups=groups, offsets=np.cumsum([0] + sizes),
                 scores=np.concatenate(scores), labels=np.concatenate(labels))
    return dict(sha256=sha256_file(path), images=len(names), sampled=sum(sizes),
                order=folds.fingerprint(list(names)))


def half_assignment(rows):
    """Partition a donor fold by whole episodes, independently of scores and labels."""
    groups = {g for _, (g, _, _) in rows}
    if len(groups) < 2:
        raise ValueError("Donor needs multiple episodes")
    order = sorted(groups, key=lambda g: folds.fingerprint(["IBR-127", g]))
    return {g: i % 2 for i, g in enumerate(order)}


def donor(rows):
    """The RGB model excluded this fold. Train the correction on its opposite half."""
    halves = half_assignment(rows)
    corrected, specs = {}, []
    for held in (0, 1):
        training = [item for _, item in rows if halves[item[0]] != held]
        head, receipt = correction.fit(training)
        specs.append(dict(held=held, head=asdict(head), training=receipt))
        for name, (group, x, y) in rows:
            if halves[group] == held:
                if name in corrected:
                    raise ValueError("Repeated donor image")
                corrected[name] = (name, group, margin(head, x), y)
    return [corrected[name] for name, _ in rows], dict(halves=halves, fits=specs)


def run(fit, legacy, prior, seed, out):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    out.mkdir(parents=True, exist_ok=False)
    runs = legacy / "ibr99"
    study = baseline(prior, seed)
    rows, plan = folds.roster(fit)
    if (folds.fingerprint(plan) != e8.PLAN_SHA or sha256_file(fit / "records.jsonl") != study["records"]
            or sha256_file(fit / "manifest.json") != study["manifest"]):
        raise ValueError("Changed development roster")
    chosen = residual.selection([r["sample_id"] for r in rows])
    splits = [folds.partition(fit, i) for i in range(folds.FOLDS)]
    data = [folds.dataset(fit, s["evaluation"]) for s in splits]
    base = dict(seed=seed, plan=e8.PLAN_SHA, transfer=DEVELOPMENT[seed], source=sha256_file(__file__),
                split=folds.SPLIT_SHA, **transfer.FLAGS)
    external = []
    for fold, (split, dataset) in enumerate(zip(splits, data, strict=True)):
        model, _, sha = e8.fold_model(runs, split, seed)
        spec = study["folds"][fold]
        if (sha != spec["test_model"] or fold != spec["fold"]
                or {tuple(sorted(k["omitted"])) for k in spec["training_models"]} !=
                {pair for pair in nested.PAIRS if fold in pair}):
            raise ValueError("Unexpected external donor")
        head = correction.Correction(**spec["head"])
        for name, (group, x, y) in transfer.sample(model, dataset, chosen):
            external.append((name, group, margin(head, x), y))
        print(seed, "external donor", fold, flush=True)
    bank = pack(external, out / "external.npz")
    write_json(out / "external.json", dict(**base, bank=bank, role="external"))
    del external
    # Each leave-two-fold-out model serves two directions. In either direction
    # the outer evaluation fold is absent from both fitting stages.
    for a, b in nested.PAIRS:
        spec = nested.inner_split(rows, plan, (a, b))
        model, _, sha = nested.load(runs, seed, spec)
        for outer, source in ((a, b), (b, a)):
            donors = study["folds"][outer]["training_models"]
            matches = [d for d in donors if d["fold"] == source]
            if (len(matches) != 1 or matches[0]["checkpoint"] != sha
                    or set(matches[0]["omitted"]) != {outer, source}
                    or set(splits[source]["evaluation"]) & set(splits[outer]["evaluation"])):
                raise ValueError("Leaking donor bank")
            values, details = donor(transfer.sample(model, data[source], chosen))
            stem = out / f"{outer}-{source}"
            bank = pack(values, stem.with_suffix(".npz"))
            write_json(stem.with_suffix(".json"), dict(**base, role="inner", fold=outer, donor=source,
                                                        model=sha, bank=bank, **details))
        print(seed, "cross-fitted", a, b, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("fit", "legacy", "prior", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=folds.SEEDS, required=True)
    run(**vars(parser.parse_args()))
