"""Post-hoc E7 channel interventions on public development validation only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from ml.coc.checkpoint import load_checkpoint
from ml.data_pipeline.public_common import sha256_file
from ml.eval import coc_e8 as e8
from ml.train import coc_folds as folds, coc_residual as residual, coc_temporal as e7


# In E7 the 12 channels after the current nine are 3 previous logits, 3 RGB,
# signed and absolute change, texture, mean absolute change, correlation, age.
CF = e7.CURRENT + 10
MASKS = {
    "without_correlation": (CF,),
    "correlation_only": tuple(i for i in range(e7.CURRENT, e7.CHANNELS) if i != CF),
    "past_scores_only": tuple(range(e7.CURRENT+3, e7.CHANNELS)),
    "past_rgb_only": (*range(e7.CURRENT, e7.CURRENT+3), *range(e7.CURRENT+6, e7.CHANNELS)),
    "changes_only": tuple(range(e7.CURRENT, e7.CURRENT+6)),
}


def censor(x, arm):
    masked = x.clone()
    masked[..., list(MASKS[arm])] = 0.
    return masked


class Intervention(nn.Module):
    def __init__(self, arm, head):
        super().__init__()
        self.arm = arm
        self.head = head

    def forward(self, x):
        return self.head(censor(x, self.arm))


def trial(human, database, source, controls, original, seed, out):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    path = original / str(seed)
    if sha256_file(path/"trial.json") != e8.E7_REPORTS[seed]:
        raise ValueError("Unrecognized E7 control")
    reference = json.loads((path/"trial.json").read_text())
    base = controls / f"cosine-{seed}" / "last.pt"
    if (sha256_file(base) != reference["checkpoint"]
            or sha256_file(path/"heads.pt") != reference["heads"]
            or sha256_file(Path(e7.__file__)) != reference["train_sha256"]):
        raise ValueError("E7 model artifact changed")
    state = torch.load(path/"heads.pt", map_location="cpu", weights_only=True)
    heads = {}
    for name in ("current", "temporal"):
        h = residual.Head(name)
        h.load_state_dict(state["research_e7"][name])
        heads["weighted_"+name] = h.eval()
    rows, _ = folds.roster(human)
    names = [r["sample_id"] for r in rows]
    data = folds.dataset(human, names)
    val = e8.validate_assets(human)
    history = e7.check_history(source, database, data, val, e8.MANIFEST_SHA)
    model, _ = load_checkpoint(base)
    pixels, truth = e7.training_samples(data, model, source, history)
    counts = e8.coc_e5.FIT_PIXELS[e7.SIZE]
    if torch.bincount(truth).tolist() != reference["fit_pixels"]:
        raise ValueError("E7 training sample changed")
    out.mkdir(parents=True, exist_ok=False)
    losses = {}
    for name in MASKS:
        head, curve = residual.fit(censor(pixels, name), truth, counts, seed, "temporal", "weighted")
        losses[name] = curve
        heads[name] = Intervention(name, head).eval()
        print(seed, name, curve[-1], flush=True)
    del pixels
    frames = e8.evaluate(val, human, model, source, history, heads, reference)
    torch.save({k: heads[k].head.state_dict() for k in MASKS}, out/"heads.pt")
    result = dict(seed=seed, masks=MASKS, post_hoc=True, final_test_used=False, runtime_eligible=False,
                  heads=sha256_file(out/"heads.pt"), reference=e8.E7_REPORTS[seed], losses=losses,
                  source={**e8.sources(), "ablation": sha256_file(Path(__file__))}, frames=frames)
    with (out/"result.json").open("x") as f:
        json.dump(result, f, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("human", "database", "source", "controls", "original", "out"):
        cli.add_argument("--"+k, type=Path, required=True)
    cli.add_argument("--seed", type=int, choices=folds.SEEDS, required=True)
    trial(**vars(cli.parse_args()))
