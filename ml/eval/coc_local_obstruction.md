# IBR-111 single-image patch obstruction audit

This study compares image-local appearance with the archived registered
texture-persistence warning on 645 public development exposures from 137
observing episodes. The occurrence of obstruction is scored against the
published partial survey. A frame is proven high when the annotated
obstruction alone exceeds 30% of the camera footprint. It is proven low
when the annotated obstruction plus every unmarked pixel is at most 30%.
The remaining frames have an ambiguous cutoff outcome.

## Results

At the archived budget of 64 warnings plus the common geometry-missing
case, neither local patch model warned on a provably high-obstruction
frame.

| Warning rank | High flagged of 25 | Low flagged of 134 | Ambiguous flagged of 485 |
|---|---:|---:|---:|
| Registered texture persistence | 16 | 0 | 48 |
| Native 512 local patch | 0 | 26 | 38 |
| 128-grid local patch | 0 | 26 | 38 |
| Pooled native features | 2 | 5 | 57 |
| Position only | 2 | 15 | 47 |

The native-minus-texture high warning difference was −64.0 percentage
points (paired whole-episode bootstrap 95% range −84.6 to −40.9).
The low warning difference was +19.4 points (12.5 to 26.6). Deleting
any one episode left the high difference between −69.6 and −59.1
points. At the fixed top-10% budget, texture flagged 15 high and one
low versus zero high and 28 low for native. The prospective native
cutoff warned on zero high and 28 low among 58 ranked warnings.

In the verified-pair group, texture warned on 16 of 19 high and zero
of 15 low cases versus zero high and one low for native. Without a
verified pair, both missed all six high cases, and native warned on
25 of 119 low versus zero for texture. Texture spent 57 of its 64
ranked warnings on verified pairs, compared with four for native.
These subgroup counts keep the original full-cohort warning decisions.
Pair availability was associated with provability and severity, and
only one provable high case came from the later camera era.

The patch cutoff localized annotated obstructions on the sampled native
grid. It scored 949,562 sampled clear, 1,185,454 sampled cloud and
186,577 sampled obstruction positions.

| Patch score | Clear false calls | Cloud false calls | Obstruction recall | Obstruction IoU |
|---|---:|---:|---:|---:|
| Native 512 local patch | 1.62% | 7.36% | 34.39% | 22.19% |
| 128-grid local patch | 1.71% | 7.32% | 34.43% | 22.19% |
| Pooled native features | 6.51% | 4.00% | 3.35% | 2.11% |
| Position only | 2.29% | 3.90% | 3.03% | 2.22% |
| Native scores shuffled within each image | 7.42% | 8.41% | 9.75% | 5.10% |

Native recall exceeded within-image shuffling by 24.64 points
(whole-episode bootstrap range 18.53 to 33.44). Native and 128-grid
recall differed by −0.034 points (−0.151 to +0.080). Native binned AUC
was 0.536 against cloud and 0.735 against clear. The patch model's
localization did not carry over to the whole-camera warning constructed
from its mean score. No cutoff outcome is inferred for ambiguous frames.

## Method

Four ridge logistic patch models use the same fitting routine. Native and
128-grid models use luma, colour, relative contrast, bright and dark
residuals, and valid-neighbor gradients. The local windows are 11 and
27 native pixels versus 3 and 7 downsampled pixels. A pooled control
repeats the native image-level feature means. The position-only control
uses image coordinates, radial distance, distance to the registered
camera boundary, and a fixed grid of spatial bases. A fifth pixel
diagnostic permutes the trained native scores within each image. That
keeps frame scores and score distributions fixed while changing where
scores are placed.

A capture-ID-derived phase selects one native pixel in each active 4 × 4
tile. At most 64 sampled pixels per published class and frame enter a
fit. Camera-wide frame scores average the patch scores on the whole
active sample lattice. Evaluation records class-specific call rates,
binned AUC and obstruction IoU over the annotated sample positions only.
Those scores measure reproducibility against published classes. Unknown
pixels remain unknown.

The five outer models use the frozen E8 episode splits. Each of ten
additional fits omits two whole folds. Four such fits supply the
out-of-episode scores used to calibrate each outer fold's thresholds.
The calibrated image cutoff targets the highest 10% of the inner
frame scores. The calibrated patch cutoff targets the highest 5% of
inner visible pixels by a 1,024-bin histogram. Both use strict
greater-than cutoffs and preserve ties. The retrospective ranking
comparisons evaluate the largest 10% and the exact frozen persistence
warning count in each outer fold. These ranking comparisons have
evaluation-set budgets. The registered persistence rank uses the
median available archived score and counts each exposure once. Three
ambiguous frames have numerical scores from only two baseline seeds.
The prospective baseline preserves all three calls on those frames,
including the original hard veto from the seed with an unavailable
score. The one frame with geometry unavailable receives a warning
from every arm and does not enter the method rankings.

## Replay on node01

```bash
run=/scratch/achernar_ml_runs/achernar-coc-runs/ibr111-local-obstruction-20261228T220704Z
cd "$run"
sha256sum --quiet -c source.sha256
sbatch --partition=cpu --nodelist=node01 --cpus-per-task=2 --mem=4G --time=00:20:00 \
  --wrap='bash ./replay.sh "$PWD/replay-check" && diff -rq final replay-check'
```

The replay validates the fixed design, public roster, registration
metadata, image and mask bytes, and archived persistence receipt.
`ranked.csv` includes per-fold ranks, proof status, registered history
eligibility, warning decisions, camera era and geometry. `summary.json`
records episode-level uncertainty, fit exclusions and class-level
controls. The independent run checker validates all 645 native proofs,
the 15 exclusion partitions, the five nested calibration rosters and
the frozen texture score joins. Slurm 4987 reproduced all three
analysis outputs byte for byte.
