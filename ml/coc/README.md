# COC segmentation research runbook

## Camera-domain transfer (20 October 2026)

The accepted models learned from processed Lenghu fisheye imagery. R50 kit-lens
views differ in projection, field of view, rendering and scene content; telescope
views are unsupported. The live validation panel now requires an operator-declared
camera view before reporting cloud cover, records structured optics, and clears
the region/frozen review when that context changes. Local accuracy is unmeasured.

Existing bundles retain their hash-bound square preprocessing. Explicit offline
geometry experiments compare `square`, `letterbox` and overlapping square `tiles`,
with native-coordinate outputs. Padding is removed and overlapping logits are
averaged before argmax/coverage; a pixel contributes only once. This does not
rectify a fisheye projection, add model detail or establish better accuracy.

An input-only [80-image R50 review packet](../../docs/coc-domain-transfer-2026-10-20/review-packet/index.html)
is prepared with native images, empty independent regions and all-ignore masks.
Follow its `HOW_TO_REVIEW.md`; a named person must draw/approve the masks. Inspect
that packet before looking at experimental predictions. It has zero approved
labels; provisional five-class labels and assistant ROIs are not training truth.

After human adjudication, compare the frozen geometries on the same development
images, using a fresh output path:

```sh
"$COC_PYTHON" -m ml.coc.transfer \
  --bundle ml/artifacts/coc/human-teacher-tiny-v1 \
  --dataset docs/coc-domain-transfer-2026-10-20/review-packet \
  --modes square letterbox tiles --output /absolute/path/to/new-transfer-report
```

Repeat with the human-only bundle for a matched comparison. Partial masks yield
annotated-pixel metrics; precise ROI coverage error requires complete ROI labels.
The command refuses an unapproved packet and never opens final-test/calibration
roles. Single-image diagnostics use `--image PATH --roi MASK --view-domain wide_field`
instead of `--dataset`; they report no accuracy.

To adapt weights, explicitly freeze the complete conservative group as `role=train`
with `role_frozen_before_adaptation=true` and `training_approved=true` on each approved
training record. Keep genuinely independent nights/groups separate. Existing R50
images may be development or training, never an independent holdout; they cannot
be split into train/validation using adjacent images or crops.

```sh
"$COC_PYTHON" -m ml.train.adapt_cloud_segmentation \
  --checkpoint ml/checkpoints/coc/human-tiny-v1/best.pt \
  --local-root /absolute/path/to/adjudicated-local-dataset \
  --epochs 3 --output /absolute/path/to/new-adaptation-run
```

The trainer uses native square tiles and approved train-role masks only. It saves
a fixed-epoch research `last.pt`, no validation-selected checkpoint or live bundle.
Use `ml.coc.transfer --checkpoint .../last.pt --modes tiles` to evaluate that candidate
on separately frozen local groups; legacy square prediction/export/evaluation reject
its geometry. Adaptation loss is not validation, and local-only fine-tuning may
forget source behavior. Independent local evaluation, calibration and a new
geometry-aware export/runtime parity contract remain necessary before deployment.
See the [execution report](../../docs/coc-domain-transfer-2026-10-20/README.md).

This implementation makes the optional segmentation auxiliary task in the v6
COC plan executable. Its versioned contract is `coc-segmentation-v1`: rendered
RGB images produce three pixel logits, ordered **sky=0, cloud=1,
contamination=2**. Human target value **255 means ignore**. Unannotated or
conflicting regions never become clear-sky examples.

The five legacy diagnostic names—clear, thin, moderate, heavy and overcast—are
not training targets here. Segmentation coverage does not identify optical
transparency, rain risk, or the correct decision to pause observing. The legacy
`CloudClassifier` constructor remains explicitly unsupported; use
`CloudSegmenter` for this separate task. These artifacts carry
`runtime_eligible=false` and confer no daemon or equipment-control authority.

## Data and model contract

The reviewed adapter at `ml/data/public/lenghu_sky8_human` contains the complete
1,111-image partially annotated Lenghu benchmark. Its frozen partitions are:

| Partition | Source records | Eligible images | Temporal episode groups | Annotated pixels at native 512×512 |
| --- | ---: | ---: | ---: | ---: |
| Training | 768 | 767 | 167 | 22.22% |
| Validation | 150 | 150 | 28 | 19.89% |
| Reserved final test | 193 | 193 | 47 | 24.15% |

One training image, `2018-05-15-17-19-12`, has only excluded open annotations and
therefore has no supervised pixels. The loader omits it from training. The
reported annotation fractions use all native source records; resized run
metrics record the annotation support actually used at that resolution.

Groups conservatively join adjacent filename dates and exact RGB duplicates.
The filename timezone and astronomical nighttime status remain unverified.
Both source camera eras appear in every partition, so an era breakdown does
not establish unseen-camera performance. These are source-domain episode
groups, not certified independent nights or local Canon R50 validation.

The training inspector checks image/mask hashes, class ontology, and separation
of sample IDs, ancestors, duplicate-image hashes and episode groups. RGB inputs
are bilinearly resized to a square and divided by 255; categorical targets use
nearest-neighbor resize. Only training receives paired rotations and flips.
The trainer derives inverse-square-root class weights from training pixels at
the selected resolution. Validation uses unweighted partial cross entropy.

| Variant | Parameters | Architecture |
| --- | ---: | --- |
| `tiny` | 27,499 | Depthwise separable U-Net, base width 8, GroupNorm |
| `small` | 98,259 | Same architecture, base width 16 |

Neither downloads pretrained weights. Training sizes must be at least 32 and a
multiple of 16; the examples use 128×128. Hold architecture and resolution
fixed when comparing human-only and teacher-expanded training. Changing both
capacity and data at once cannot isolate the value of the public expansion.

Almería is a separate daylight diagnostic source. This trainer deliberately
requires the reviewed Lenghu human adapter rather than silently pooling those
domains. Dataset intake and its source/license records are described in
`ml/data_pipeline/PUBLIC_DATA.md`.

## Setup and checks

Run commands from the repository root. The lock file records the Python 3.12
macOS arm64 dependency closure used for this implementation; another platform
needs its own installation and numerical-parity checks.

```sh
cd /Users/ibrahimshahid/Documents/Github/Achernar.tech
export COC_ENV=/private/tmp/achernar-coc-python
export UV_CACHE_DIR=/private/tmp/achernar-coc-uv-cache
uv venv --python 3.12 "$COC_ENV"
uv pip install --python "$COC_ENV/bin/python" -r ml/requirements-coc.lock.txt
export COC_PYTHON="$COC_ENV/bin/python"

"$COC_PYTHON" -m pytest -q \
  ml/tests/test_cloud_segmentation_model.py \
  ml/tests/test_cloud_segmentation_metrics.py \
  ml/tests/test_cloud_segmentation_pipeline.py \
  ml/tests/test_coc_experiment_comparison.py \
  ml/tests/test_public_cloud_import.py
```

The isolated environment is temporary and may need recreating after system
cleanup. `ml/requirements-coc.txt` records the direct dependencies;
`ml/requirements-coc.lock.txt` pins their complete installed closure. The tests
cover model/loss contracts, ignored pixels, episode metrics, paired transforms,
provenance rejection, and an actual synthetic-fixture training/export round
trip. Synthetic fixtures establish execution correctness, not astronomical
quality.

The human adapter must already exist. To create it independently of the large
teacher release:

```sh
"$COC_PYTHON" -m ml.data_pipeline.import_public_cloud \
  --root ml/data/public --dataset lenghu
```

This small import is sufficient for the initial human-only experiment. It does
not require the approximately 79 GB bulk release.

## Human-only experiment

Use a fresh output directory for every run; the trainer rejects nonempty
directories. The following is an explicit CPU baseline configuration:

```sh
"$COC_PYTHON" -m ml.train.train_cloud_segmentation \
  --human-root ml/data/public/lenghu_sky8_human \
  --output ml/checkpoints/coc/human-tiny-experiment01 \
  --variant tiny --size 128 --epochs 12 --batch-size 16 \
  --learning-rate 0.001 --seed 17 --device cpu --threads 4
```

`--device auto` selects an available CUDA or MPS backend before CPU. Backend
availability alone does not establish performance parity; the explicit CPU
configuration provides a reproducible local starting point. `--no-cache`
reduces resident dataset memory. `--no-augment` permits a separately named
augmentation ablation.

Training writes `run.json`, epoch `history.json`, `last.pt`, the
validation-selected `best.pt`, and a final validation-only `quality.json`.
Metadata records configuration, versions, dataset fingerprints, source hashes,
class weights and research status. Keep checkpoint and sidecars together and
do not edit them after training. Model selection uses minimum unweighted
validation partial cross entropy. The trainer does not compute final-test
performance.

The built-in reference predicts the majority class among **training annotated
pixels**. It is a segmentation reference, not a comparison against the daemon's
existing frame-level cloud heuristic: partial region labels and that heuristic
do not currently share a verified whole-frame target. Such a comparison needs
adjudicated local frame/decision labels on identical held-out groups.

The initial `human-tiny-v1` CPU experiment completed 12 epochs. Its validation
mean IoU is 0.507 versus 0.182 for the majority reference, with contamination
recall only 0.332. It remains a research baseline. See the
[execution report](../../docs/coc-implementation-2026-10-12/README.md) for the
bound artifacts, parity evidence, previews and limitations. The small variant
is implemented and tested but has not been trained in this initial experiment.

## Public temperature calibration (E4)

Use the frozen human adapter and a fresh output tree. Each run below
reserves the same 30 of 167 training episodes before data caching, class
weighting, augmentation and optimization. Within each camera era and
contamination-presence group, rank episodes by the SHA-256 of
`lenghu-e4-v1:<episode>` and reserve the first rounded 18%. The adapter
and its validation and final test assignments stay unchanged.

```sh
human=ml/data/public/lenghu_sky8_human
runs=ml/checkpoints/coc/e4
for schedule in fixed cosine; do
  for seed in 17 18 19; do
    "$COC_PYTHON" -m ml.train.train_cloud_segmentation \
      --human-root "$human" --reserve-calibration --device cpu --threads 4 \
      --learning-rate-schedule "$schedule" --weight-decay 0.0001 \
      --epochs 12 --batch-size 16 --seed "$seed" --output "$runs/$schedule-$seed" || exit 1
  done
done
"$COC_PYTHON" -m ml.eval.coc_e4 --human-root "$human" "$runs" > "$runs/assessment.json"
```

Run the evaluator on the training host with the same sources and environment.
It checks checkpoint and partition identities, recorded step rates, training
pixel counts and validation replay. Even one changed argmax across CPU
architectures can fail the exact episode comparison.

Each checkpoint gets one positive temperature fitted by unweighted log
loss on 122 reserved images. The primary comparison uses epoch 12, with
the lowest validation-loss epoch reported separately. A positive scalar
preserves class predictions. The report measures 15-bin expected calibration
error (ECE), log loss, multiclass Brier score, and risk at increasing coverage.
Tied confidence values stay together, so use the actual retained counts.
Intervals resample validation episodes, paired across models, with fitted
temperatures held fixed. Single-episode intervals are unavailable.

The guard compares mean per-seed ECE on all labeled pixels, each camera
era, labeled contamination, the other labels and the two flagged episodes.
Inspect the stacked bin counts separately. A change in confidence on this
development set cannot establish R50 accuracy or authorize control actions.

## Resolution and width on the public partition (E5)

E5 uses the **uncalibrated** E4 tiny-128 checkpoints as controls. The cosine
arm is the reference recipe and the fixed arm provides context. Retain the
E4 directories and use a different, empty tree for the new runs. The three
new arms use the same fit roster, initial rate, 492 updates, decay and
shuffle seed as the cosine control. The pairing flag initializes the wider
model normally and aligns the subsequent augmentation random draws with
those of the tiny network.

```sh
human=ml/data/public/lenghu_sky8_human
e4=ml/checkpoints/coc/e4
e5=ml/checkpoints/coc/e5
for seed in 17 18 19; do
  for spec in tiny:192 small:128 tiny:224; do
    variant=${spec%:*}
    size=${spec#*:}
    "$COC_PYTHON" -m ml.train.train_cloud_segmentation \
      --human-root "$human" --reserve-calibration --device cpu --threads 4 \
      --learning-rate-schedule cosine --weight-decay 0.0001 --pair-tiny-augmentation \
      --variant "$variant" --size "$size" --epochs 12 --batch-size 16 --seed "$seed" \
      --output "$e5/$variant$size-$seed" || exit 1
  done
done
"$COC_PYTHON" -m ml.eval.coc_e5 --human-root "$human" --e4-root "$e4" "$e5" > "$e5/assessment.json"
```

Run the evaluator on the training host. Add `--trial small128-17`, for
example, to check a single run while others train. Use a separate report
path for a single run. The scorer checks each model on its own training
grid against its validation receipt. For cross-model comparisons, it
resamples logits to the original 512×512 grid before choosing the largest
class score. Only the original annotated coordinates enter metrics.

The primary endpoint is final-epoch contamination IoU pooled across seeds.
The report includes seed-specific differences and paired episode bootstrap
intervals. A consistent gain requires every seed to improve and the lower
95% endpoint to exceed zero. Inspect contamination precision and recall,
cloud recall, sky errors, camera eras and individual episodes for tradeoffs.
The nine-pixel-square interior check is geometric. Its complement includes
the edges of incomplete annotations. No claim about physical thickness
follows from those edges.

The nearest-neighbor projection and validation-selected checkpoints are
sensitivity checks. Selection uses each model's own grid and can favor
earlier epochs. For high-resolution checkpoints, the low-pass comparison
holds weights fixed and re-expands the control's 128-pixel RGB input before
inference. This changes the input distribution. It cannot isolate all
effects of training resolution, such as relative receptive field or label
sampling. The convolution multiply-accumulate counts exclude resizing,
normalization and pooling. Tiny-224 is the closest supported square size
to small-128 by this measure. Report actual counts and timings separately.

## Inspect shared E5 misses by observing episode

This optional diagnostic uses the original E5 receipts and the 12 final
cosine checkpoints. It cannot be used to choose thresholds or qualify a
new checkpoint. The four dates were selected by absolute failure count.
The fitting comparison is in-sample. Do not move validation frames into
training or interpret a gradient or hue match as proof of label error.

On the training host, set `human`, `e4` and `e5` as above. The evidence
directory must contain the archived `assessment.json`, `fit.json` and
`overlap.json` in `$e5`. The replay checks the frozen partition, run and
checkpoint identities and episode scores. It hashes the training and
validation assets for E5 provenance. Only the 645 fitting and 150
validation images enter inference. Use a fresh directory for the votes.

```sh
votes=$(mktemp -d)
for role in fit validation; do
  "$COC_PYTHON" -m ml.eval.coc_episode_replay --role "$role" \
    --human-root "$human" --e4-root "$e4" --e5-root "$e5" \
    --out "$votes/$role.npz" || exit 1
done
```

For the offline audit, use the exact native votes from that host. Set
`geometry` to the IBR-79 registration archive containing
`registration.json` and `geometry_masks.npz`. Set `interrupt` to the
[publisher's event table](https://huggingface.co/datasets/ruiyicheng/LenghuSky-8/blob/30f97ef28201a4eb4ec639c20f19c3b166c56bcb/data/interrupt.csv).
All three inputs and the two decoded prediction matrices are hash-checked.

```sh
"$COC_PYTHON" -m ml.eval.coc_episode_audit --human "$human" --e5-root "$e5" \
  --votes "$votes" --registration "$geometry/registration.json" \
  --masks "$geometry/geometry_masks.npz" --interrupt "$interrupt" \
  --out "$votes/audit.json"
```

The audit reconstructs native polygons. A shared miss means no model
predicted contamination on that labeled pixel. A `cover` interval is a
frame-level event matched to the source timestamp using the
[publisher's half-open intervals](https://huggingface.co/datasets/ruiyicheng/LenghuSky-8#interruptcsv-contains-the-data-related-to-interrupt-events-during-data-collection).
The start counts and the end does not. Source gaps can inflate durations.
Absence from the log cannot establish that an image is clean. Geometry
edges use one 8-pixel producer tile. Annotation edges use the E5 9×9
neighborhood. `isolated` means contamination is the only annotated class
on the frame, and `large` means it covers at least one eighth of the crop.

For an appearance check, each 32×32 tile is compared with fitting tiles
from other episodes in the same camera era. References require at least
64 labeled pixels and 90% agreement among those labels. Distances are
Euclidean in RGB means, luminance standard deviation, mean absolute
adjacent difference, local minus image luminance, and crop radius, each
scaled by fitting reference standard deviation. The closest class uses
the distance to the third distinct episode per class. An example shows
the nearest individual tile per class. `remote` counts contamination pixels
farther from fitting contamination than the 95th percentile of the same
measure on fitting pixels, excluding their own episode. Checks drop radius,
pool eras, or balance reference tile counts by class. Their differences
show sensitivity to sampling density. None measure independent sample size.

## Visibility and conditional sky state (E6)

This development experiment keeps the E4 tiny128 network, three output
channels, uniform image sampling, train-only weights, paired augmentations
and 12-epoch cosine schedule. It changes what the three logits represent.
For the factorized arm, let `v = sigmoid(-z[2])` and
`q = softmax(z[:2])`. The joint probabilities in adapter order are
`[v*q[0], v*q[1], 1-v]`. A contamination pixel trains obstruction only.
Sky and cloud pixels train both visibility and conditional state. Ignored
pixels train neither. All terms share the original weighted joint likelihood
denominator. The hidden cloud state behind an obstruction is unobserved.
The quantity called visibility here describes whether the annotator can
assign a sky state. It has no physical units.

Use the same CPU host, versions, E4 cosine controls and frozen E5 assessment
as in E5. Use a fresh `e6` directory. The joint replay checks the seed 17
parameters against E4 and the evaluator checks all its paired draw hashes.
Each candidate uses the same three-class network initialization as its
control. Scoring checks every control episode against E5 and uses only the
final epoch. The saved `research.pt` files have a distinct schema and are
incompatible with the standard checkpoint loader and export pipeline.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
for trial in joint-17 factorized-17 factorized-18 factorized-19; do
  "$COC_PYTHON" -m ml.train.coc_visibility --human "$human" --controls "$e4" \
    --arm "${trial%-*}" --seed "${trial##*-}" --out "$e6/$trial" || exit 1
done
"$COC_PYTHON" -m ml.eval.coc_visibility --human "$human" --controls "$e4" \
  --assessment "$e5/assessment.json" --trials "$e6" --out "$e6/assessment.json"
```

The evaluator projects raw channels to the native annotation grid before
combining probabilities. The primary comparison uses three-class argmax.
The binary diagnostic thresholds the contamination probability at 0.5 in
both arms. Conditional sky/cloud metrics use **all** visible truth pixels
even when the model predicted obstruction. The two log-loss sums must
reconstruct the joint loss. The state mean uses only visible pixels.
The mean change in IoU pairs the same resampled dates across seeds, while
the pooled comparison sums confusion counts. The four error-selected dates
are descriptive. Adjacent images are for visual audit only. An event in
the publisher log is a frame-level observation and supplies no pixel truth.

## Previous-exposure detector (E7)

This is a development comparison on the E4/E5 split. Use the indexed
LenghuSky-8 release (`$bulk/pairs.sqlite3`, including `geometry`) and
its original image TAR files. The bundle builder uses only the fitting
and validation dates. It reads the immediate preceding JPEG on the same
calendar date when its camera mask matches and its age is in (0, 1500]
seconds. It never skips over an ineligible predecessor. If the original
JPEG members have already been extracted, add `--images "$jpeg_dir"`
to the first command. Filenames are `<previous_id>.jpg`. Both paths must
reproduce the pinned manifest of 637 fitting and 150 validation pairs.
Eight fitting images have no history.

```sh
python -m ml.eval.coc_history --human "$human" --bulk "$bulk" --out "$source"
manifest=ca55642d41c5da8d2d5bbc64a52cdb2b0c9fc0d19fc9e083c0c7ba04fafb0b40
for seed in 17 18 19; do
  python -m ml.eval.coc_temporal trial --human "$human" \
    --database "$bulk/pairs.sqlite3" --source "$source" \
    --manifest-sha256 "$manifest" --seed "$seed" --controls "$e4" \
    --assessment "$e5/assessment.json" --out "$e7/$seed" || exit 1
done
python -m ml.eval.coc_temporal assess "$e7"
```

The frozen 128-pixel cosine model supplies last-epoch RGB logits. Two
residual heads use the same fitting pixels, initialization and budget.
One sees only the present frame. The other adds previous-frame RGB,
logits, texture, local correlations, changes in brightness and elapsed
time. Neither consumes prior labels. The base model already saw the
fitting labels, so judge any gains on validation. Missing history
bypasses all corrections. A reflected history tests spatial alignment,
and a 3:1 average of current and previous logits tests simple smoothing.

The evaluator requires the original E5 validation results to reproduce
before scoring at 512 pixels. The primary check requires a contamination
IoU gain for all three seeds and a positive lower 95% paired episode
bootstrap bound against both the unmodified and current-only controls,
with no drop in pooled cloud recall. The four previously identified
dates and the other dates are reported separately. All comparisons
reuse development data. The heads are research artifacts only.

Run the trials and any model replays on the original CPU and PyTorch
environment. Cross-platform floating point differences can trip the
strict E5 reproduction check even with the correct input hashes.
The assessment itself only needs the saved trial receipts and heads.

For a separate post-hoc diagnostic, freeze the original three-class
argmax obstruction mask at native resolution. Let each head decide
between sky and cloud on the remaining pixels. This emits hard decisions
only. It verifies each trial's confusion counts and reports paired cloud
IoU and recall intervals against both controls.

```sh
python -m ml.eval.coc_temporal_gate --human "$human" --source "$source" \
  --controls "$e4" --runs "$e7" --out "$e7/gate.json"
```

## Diagnose temporal errors on development data (E7 replay and E8)

Use the E7 inputs above and a new output directory. Keep the original
`records.jsonl` with all rows so the split and receipt hashes can be
verified. Only the 645 fitting images, 150 validation images, their
masks and the 787 aligned previous JPEGs are required. Calibration,
ineligible and public test targets may be absent. The E7 replay also
needs `$bulk/geometry_masks.npz`. Do not substitute previously selected
best epochs for the original last checkpoints.

The optional E7 audit verifies every frame's confusion counts and
cross-entropy against the archived trials. It stores joint predictions
at the original labeled pixels, with the order of arms in `replay.json`.
Dates with no obstruction can contribute false positives to pooled IoU.
Keep those dates even when their individual IoU is undefined.

```sh
set -e
e8=/path/to/new-development-run
python -m ml.eval.coc_e7_audit --human "$human" --bulk "$bulk" \
  --source "$source" --runs "$e7" --controls "$e4" \
  --assessment "$e5/assessment.json" --out "$e8/audit"
```

E8 assigns the 137 fitting episodes to five disjoint folds. Train each
base network from scratch for 12 epochs. Each residual head uses the
corresponding fold's fitting images. A fold's excluded episodes provide
the evaluation data for both the base and its heads. The reused E4
validation experiment separately compares heads fitted on in-sample
and out-of-fold scores. Both see the full E4 model at validation time.
Complete all five base fits for a seed before its validation replay.

```sh
set -e
db="$bulk/pairs.sqlite3"
for seed in 17 18 19
do
  for fold in 0 1 2 3 4
  do
    python -m ml.train.coc_folds --human "$human" --seed "$seed" \
      --fold "$fold" --out "$e8/base/$seed-$fold"
    python -m ml.eval.coc_e8 --human "$human" --database "$db" \
      --source "$source" --runs "$e8" --seed "$seed" --fold "$fold"
  done
  python -m ml.eval.coc_e8 --human "$human" --database "$db" \
    --source "$source" --runs "$e8" --seed "$seed" --validation \
    --controls "$e4" --original "$e7"
  python -m ml.eval.coc_history_ablation --human "$human" --database "$db" \
    --source "$source" --seed "$seed" --out "$e8/correlation/$seed" \
    --controls "$e4" --original "$e7"
done
for option in '' --validation --ablation
do
  python -m ml.eval.coc_e8_summary --human "$human" --source "$source" \
    --runs "$e8" $option
done
for study in coc_obstruction coc_integrity coc_weights coc_prevalence coc_motion
do
  for seed in 17 18 19
  do
    python -m "ml.eval.$study" --human "$human" --source "$source" \
      --runs "$e8" trial --seed "$seed" --controls "$e4" --database "$db"
  done
  python -m "ml.eval.$study" --human "$human" --source "$source" \
    --runs "$e8" assess
done
python -m ml.eval.coc_fraction --human "$human" --source "$source" --runs "$e8"
```

Read `cv.json` first. The primary comparison fixes the original native
obstruction mask in both arms. It requires a cloud IoU improvement
for every seed, a positive lower paired 95% bound and no drop in pooled
cloud recall. Resampling uses the same episodes across seeds and arms.
Overlapping training folds and reused validation dates limit inference.
The remaining comparisons diagnose weighting, score distribution,
image alignment, contamination decisions and replay sensitivity.

`coc_motion` changes the previous image only. It compares two global
integer translations with unmodified history and a centrally tapered
change. The outer edge stays fixed. The taper overlaps 3,068 of the
10,800 registration pixels at zero shift, before detail filtering.
The estimator tries to restore the raster using agreement between outer
image patches. If support is weak the original pair is
retained. Inspect incorrect corrections and unsupported pairs as well
as IoU. A separate test translates the current image and checks whether
the duplicate screen rejects it before and after registration. The
simulated moves cannot establish camera alignment on a physical rig.

`coc_fraction` verifies the E8 controls and motion receipts, then scores
cloud / (cloud + sky) on the annotated footprint. It reproduces the hard
ratio and strict >30% predicted contamination exclusion in the research
diagnostic. The human labels cover only part of the native image. The
runtime camera region and grid differ. Read the obstruction table over
all frames, including those with no labeled visible sky. Fraction error
requires visible sky in both reference and prediction. Each episode
contributes equally after averaging its frames within each represented
seed and then its seeds. Also inspect the common three-seed cohort and
the variant without the obstruction cutoff. The 95th percentile and
counts above 25 percentage points pool individual frame/seed cases.
The 25-point count is a descriptive tail diagnostic, with no operational
trigger attached.

`coc_weights` tests a fixed score shift on the very same exposures and
model parameters. For each class, let `w = 1 / sqrt(fitting count)` from
the corresponding fold. After bilinear projection to the native grid,
compare `argmax(z_weighted - log w)` with the weighted model's ordinary
decision, and `argmax(z_equal + log w)` with the equal-weight decision.
Missing history keeps the original RGB labels. The shift requires no
threshold search. It isolates sensitivity to the class offset but cannot
undo training effects, remove weights from the RGB backbone or establish
calibration. Inspect true and false positives by episode as well as IoU.

`coc_prevalence` separately tests whether the original RGB model's
estimated obstruction area can tell when to use this shift. It reads
the verified `geometry_masks.npz` beside `pairs.sqlite3`. The area
denominator includes all producer-supported camera tiles at 128 × 128.
The paired rule retains weighted obstruction only when both current
and preceding areas exceed the fitting fold's labeled obstruction share.
It always preserves the unshifted temporal sky/cloud choice when a pair
is available. The label masks are partial. Their class distribution
can differ from whole-camera coverage, so treat this as a diagnostic.

`coc_guarded.classify_batch` accepts one to sixteen triples of current
and previous `Exposure` objects and the expected predecessor ID. A trusted
capture index must provide the order, camera identity, geometry and clock.
The tensors are float32 CPU RGB in [0, 1] at 128 × 128. Missing, expired,
incompatible or identical prior frames bypass the temporal correction.
`coc_integrity.screened_pair` optionally filters likely re-encodings and
uniform brightness offsets before classification. Retain its diagnostic
alongside the classifier result. Neither check proves registration or
capture identity. The E8 replay uses batches of 16 with a shorter last
batch. Near ties can round differently for a different batch shape.
Outputs are research-only native 512 × 512 hard labels for the public
camera. No R50 calibration, probability interpretation or safety decision
is implied.

### Test when to withhold a cloud-fraction estimate

Use the same isolated development assets, frozen geometry and original
cosine checkpoints as E8. Start with fresh copies of the `base`, `cv`
and `validation` directories from a complete E8 run. These commands
fit 30 additional small RGB networks and the two matched corrections
for each. The outer models are reused. The coverage audit only needs
the outer receipts, so it can run before the inner fits.

```sh
set -e
runs=/path/to/new-reporting-run
mkdir "$runs"
cp -R "$e8/base" "$e8/cv" "$e8/validation" "$runs/"
for seed in 17 18 19
do
  python -m ml.eval.coc_risk_inputs --human "$human" --database "$db" \
    --source "$source" --runs "$runs" --seed "$seed" --controls "$e4"
  python -m ml.eval.coc_area_bounds --human "$human" --database "$db" \
    --source "$source" --runs "$runs" --seed "$seed" --controls "$e4"
  python -m ml.eval.coc_area_heads --human "$human" --database "$db" \
    --source "$source" --runs "$runs" --seed "$seed" --controls "$e4"
  for pair in 0 1 2 3 4 5 6 7 8 9
  do
    python -m ml.train.coc_nested --human "$human" --database "$db" \
      --source "$source" --runs "$runs" --seed "$seed" --pair "$pair"
    python -m ml.eval.coc_risk_inputs --human "$human" --database "$db" \
      --source "$source" --runs "$runs" --seed "$seed" --pair "$pair"
  done
done
python -m ml.eval.coc_risk --human "$human" --database "$db" \
  --source "$source" --runs "$runs"
```

The outer evaluation fold and the inner fold supplying each risk-training
example are both excluded from the RGB and residual fits. Each unordered
pair of omitted folds serves both directions. Thus inner models train on
three fifths of the development folds and outer models on four fifths.
For the separate reused validation dates, training uses all out-of-fold
development predictions. Treat those dates as descriptive.

The camera rule starts with original RGB obstruction coverage on producer
content at 128 × 128. Missing geometry or strictly more than 30% blocked
prevents reporting. A fixed ridge-logistic screen uses only camera features
such as uncertainty, texture and current versus temporal disagreement.
It uses a 0.05 penalty on standardized coefficients. Its cutoff withholds
the highest 10% of training scores, rounding the count down and retaining
ties at the threshold. The withheld share can change on new episodes.

The target is more than 30% annotated obstruction or an absolute
cloud-fraction error above 25 percentage points on native annotations.
If the predicted visible fraction is undefined on a low-obstruction
annotation, there is no binary training target. Those camera-admitted
examples still participate in the cutoff. The report counts unknown
outcomes separately. Compare both types of error, lost good reports
and total reports. The `*_matched` controls sort an entire evaluation
block to compare equal coverage. They and the 5/10/20% sorted
sensitivities cannot make online decisions. The interval resamples
whole episodes jointly across seeds. The `passes` field concerns this
development comparison only. Validation has no pass flag.

The `area-<seed>.json` audit changes the footprint in stages, keeping the
original logits. It also bounds the true camera fraction by allowing all
unlabeled pixels to take any class. A range straddling the cutoff cannot
identify the correct whole-camera decision. Native annotations cover
only part of an image. Neither a regional target nor the camera estimate
compared with that regional target establishes full-camera accuracy.

`area-heads/<seed>.json` replays each frozen current and temporal
correction, with and without class weighting, at that same camera cutoff.
It verifies the native confusion tables and original area, then counts
each 4 × 4 cell's annotated pixels separately. The offset sensitivity
subtracts log class weights on the producer grid only when history is valid.
On a known-high image a decline is correct. On a known-low image a
decline is a false alarm. Keep ambiguous and missing cases separate.
These retrospective comparisons never train or select the reporting rule.

After both the reporting and area runs, compute sharp bounds on how many
camera reports could be unsafe on the full content area.

```sh
python -m ml.eval.coc_reporting_bounds --runs "$runs"
python -m ml.eval.coc_conditional --runs "$runs"
```

For each image, enumerate possible visible pixel counts and all distinct
error outcomes at their integer cloud-count boundaries. The three model
seeds and every reporting policy share the same unknown labels. The
`possible_bad` and `screen_minus_arm` intervals in `report-bounds.json`
allow every completion consistent with the annotations. They describe
missing information and carry no sampling probability.

The optional `coc_conditional` sensitivity check verifies the earlier
scores and reuses the same inner and outer splits. It fits the probability
of high obstruction and the probability of a large cloud-fraction error
given low obstruction separately. It combines them as `p + (1 - p) * q`.
The comparison includes the original one-stage rule at matched coverage
and the larger of the two training percentiles for obstruction and sky
uncertainty. This reuses observed development results and is exploratory.

### Bound the whole-camera effect of using the preceding exposure

Use the outer controls, camera features and area files created above.
The two-stage risk fits are unnecessary for this comparison.

```sh
for seed in 17 18 19
do
  python -m ml.eval.coc_camera_fractions --human "$human" --database "$db" \
    --source "$source" --runs "$runs" --seed "$seed" --controls "$e4"
done
python -m ml.eval.coc_camera_bounds --runs "$runs"
```

Both sky models use the same RGB obstruction map and camera exclusion.
Each producer cell covers 16 native pixels. Count the exact labeled
subpixels for a matched-area diagnostic. Compare entire camera estimates
only on images with some confirmed visible sky. Average within seed and
episode, then over represented seeds, then over episodes.

`camera-bounds.json` reports differences in absolute cloud-fraction
error in percentage points. Negative values favor the temporal model.
For the unrestricted interval, every missing pixel may be clear, cloudy
or obstructed. The same image has one unknown truth across models.
The difference of absolute errors is piecewise linear in that fraction.
Test the closest attainable integer fractions on both sides of each
model prediction and at each boundary. The 5, 10 and 20 point scenarios
assume an upper limit on the departure from the annotated cloud share.

Keep the range of label completions separate from bootstrap variation
of its endpoints across episodes. The known-low subset requires human
labels. It cannot serve as an online gate. The development priority
order ranks complete image annotations by the width they would remove,
assuming equal costs and a fixed evaluation population. The resulting
sample is deliberately selected and cannot certify generalization.

## Independent development drafts and guarded reporting

The public review packet uses the first 50 entries of the frozen 248-image
priority list. Keep the two reader groups separate from the evaluation
inputs. All six drafts, reconciled layers and manual exports are provisional.
The workflow never modifies a producer mask, changes the evaluation cohort,
unlocks an image for training, or writes a production model.

On node01, allocate a fresh run with `python3 -m ml.run_storage coc <name>`.
Existing inputs under `/scratch/achernar_ml_runs/achernar-coc-runs` include
the original E8 evidence in `legacy-ibr78/ibr99` and `legacy-ibr78/ibr100`,
the verified predecessor images in `legacy-ibr78/ibr94-source`, and the
first review in `ibr104-campaign50`. The latter contains `viewer`,
`priority.csv`, `geometry_masks.npz`, a link to the public development
dataset at `human`, and the frozen proposals under `work`. The viewer
supplies current images for the authorized 50 and retains the original
packet revision. Keep the data drive, training sets and test partitions
separate.

### Prepare and freeze a review

For a new review set `run` to the fresh directory. To replay with the
same code, keep the existing freezes and write audit results to fresh
paths. After a change to the rasterizer or vote checks, copy only the
original reader submissions, images and context into fresh work folders.
Freeze and audit those copies. Commands use Bash arrays and the existing
COC environment. Run with `set -euo pipefail`.

```bash
root=/scratch/achernar_ml_runs/achernar-coc-runs
audit="$root/ibr104-campaign50"
packet="$audit/viewer"
history="$root/legacy-ibr78/ibr94-source"
camera="$root/legacy-ibr78/ibr100"
work="$run/work"
mkdir "$work"
queue=(--packet "$packet" --priority "$audit/priority.csv")
python -m ml.eval.coc_campaign prepare "${queue[@]}" --work "$work"
cp ml/eval/coc_review_assets/protocol.txt "$work/protocol.txt"
python -m ml.eval.coc_review_bundle prepare "${queue[@]}" --work "$work" --history "$history"
```

Give each reader a private copy of `raw/` and the protocol. The second
team also gets `temporal/previous/` and `temporal/context.json` next to
its own `raw/`. Each reader sees only the anonymous images, elapsed
times where supplied, and instructions. Collect one `proposals.json`
per reader in `reviewA/`, `reviewB/` and `primary/` within each work
directory. For a fully blind comparison, freeze both teams before
opening any reference checks or revising the protocol. If a later pass
responds to errors seen in an earlier audit, describe it as exploratory.

```bash
for pass in "$work" "$work/temporal"; do
  python -m ml.eval.coc_campaign freeze "${queue[@]}" --work "$pass"
done
for pass in "$work" "$work/temporal"; do
  python -m ml.eval.coc_campaign audit "${queue[@]}" --work "$pass" \
    --runs "$camera" --audit-root "$audit" --out "$pass/results.json" \
    | tee "$pass/issued.sha"
done
python -m ml.eval.coc_review_bundle build "${queue[@]}" --work "$work" \
  --history "$history" --out "$run/viewer" \
  --initial-audit-sha256 "$(cat "$work/issued.sha")" \
  --temporal-audit-sha256 "$(cat "$work/temporal/issued.sha")"
```

The freeze binds raw images, review hashes, the queue and the rasterizer.
It rejects identical vote maps even if notes or formatting differ.
Store the two printed audit hashes in the independent run record at issue
time. Use those recorded values to check the receipts before repackaging.
Recomputing digests from editable results defeats this check. Class recall
includes all reference pixels of that class, including unresolved votes.
Reproduce older studies with their original source snapshot. For a replay
choose fresh output names. The bundle additionally checks prior-image hashes,
order, geometry identifiers from the public manifest and same-day membership.

The full-vote layer resolves three different votes with the third reader's
class for sensitivity analysis only. The agreement layer requires three
certain votes and excludes a three-pixel rim. The copy button also requires
matching confident votes across passes, some same-class support in each
overlap check and no conflicting confident votes on the published pixels
of that image. These checks cannot measure accuracy on unlabeled pixels.

Open `viewer/index.html` offline. The editor starts empty. Inspect the
current and earlier exposures, leave uncertain pixels open, and export a
draft before closing. Copied proposals remain separate until painted
by an operator, even for a same-class edit. The editor resumes only
`achernar-public-sky-operator-v1` files. Both calculators score only
the marked pixels from such an export. Older drafts lack this distinction
and can enter a calculator as sensitivity scenarios only. An operator
export is a self-reported draft and still needs review. Validate a draft
and recalculate the original bounds with the following command.

```bash
python -m ml.eval.coc_campaign score "${queue[@]}" --work "$work" \
  --runs "$camera" --draft "$draft" --out "$run/draft-score.json"
```

### Check how much the result depends on the drafts

After building the calculator, record the SHA-256 of its
`verification.json` with the run. Use the recorded value as `receipt`.

```bash
python -m ml.eval.coc_review_robustness --score "$run/score" \
  --priority "$audit/priority.csv" --verification-sha256 "$receipt" \
  --out "$run/robustness.json"
```

Each percentage permits up to that fraction of the proposed pixels **in
each image** to have a different class. All open pixels stay unrestricted.
For each possible integer visible count, the algorithm determines the
attainable cloud counts and checks the two sides of every model breakpoint.
Each image retains one common truth across seeds. A separate scenario lets
one or more entire observing episodes lose every proposed label, preserving
their original data and weights. The two worst endpoints may come from
different episodes. Neither experiment estimates how often errors occur.

The planning bound spends each remaining image’s entire uncertainty width
in the most favorable direction. It gives a necessary number of perfect
additional reviews before a sign could possibly be established. More may
be needed, and no amount in the queue is guaranteed to settle the sign.
It is never a rule to select annotations based on their effect on a model.

### Evaluate the reporting chain

Use the same public development directory and pairing database as the E8
study. Set `human` to `$audit/human` and `db` to the read-only
`lenghu_sky8_bulk/pairs.sqlite3` on node01. Restrict the replay to the
645 fit images. The numeric shadow report is a diagnostic and must stay
separate from weather safety and equipment control.

```bash
args=(--human "$human" --database "$db" --source "$history" --runs "$root/legacy-ibr78/ibr99")
python -m ml.eval.coc_obstruction_screen "${args[@]}" --out "$run/rgb.json"
python -m ml.eval.coc_sky_replay "${args[@]}" --out "$run/replay.json"
python -m ml.eval.coc_sensor_texture "${args[@]}" --out "$run/texture.json"
inputs=(--runs "$root/legacy-ibr78/ibr99" --replay "$run/replay.json" --screen "$run/texture.json")
python -m ml.eval.coc_release_audit "${inputs[@]}" --out "$run/joint.json"
python -m ml.eval.coc_preserve_warnings "${inputs[@]}" --out "$run/veto.json"
python -m ml.eval.coc_repeatability --warnings "$run/veto.json" --out "$run/agreement.json"
python -m ml.eval.coc_review_score --packet "$run/viewer" --priority "$audit/priority.csv" \
  --runs "$camera" --joint "$run/joint.json" --warnings "$run/veto.json" --out "$run/score"
```

Keep `score/` separate from the blind review. It contains model predictions.
After finishing the annotation, open `score/index.html` and load a JSON
export. The calculator uses integer-visible-pixel extrema and the original
episode weights. Its three populations differ. The two screened populations
contain only reports the respective rules retained, and can include many
single-frame fallbacks. A shorter range there can reflect abstention.

- The original RGB model owns every obstruction pixel. Only visible
  sky versus cloud can change. A trusted index independently binds the
  payload, camera, geometry, timestamp and immediate predecessor. The
  optical tests also look for repeats, response changes and unsupported
  shifts. A digest cannot detect distortions already present at ingestion.
- Unusable history falls back to the matched current-only correction, then
  original RGB if that correction is unavailable. Missing geometry and
  more than 30% estimated obstruction block numerical reports. The diagnostic
  also withholds when over a quarter of visible pixels have low conditional
  odds or disagree with the matched current prediction. Flipping all
  low-margin decisions gives a sensitivity range conditional on the RGB mask.
- The obstruction fits use disjoint observing episodes and only provable
  full-camera cutoff outcomes for the main screen. Ambiguous cases remain
  in the coverage and bad-report audit. Compare the learned scores at
  training-derived cutoffs. Retrospective equal-count comparisons consume
  evaluation ranks and cannot act as prospective thresholds.
- `coc_sky_report` checks the 128-grid active pixels against the registered
  camera and producer mask. A changed mask, even with a matching name,
  prevents a percentage. Only an independently verified pair can trigger
  a repeat veto. Unverified predecessor content cannot affect the current
  prediction or independently force a repeat veto.
- `coc_reviewed_sky.classify` composes the two routes for a matching
  development fold. A suspected repeat retains the single-image labels and
  withholds the number. With `preserve_warnings=True`, either the RGB-only
  risk model or the current-image model with a history-availability
  indicator can also veto the estimate. This rule followed inspection
  of failures, as did the across-seed check. Both need independent validation.
- For the historical bad-report definition, count an error above 25
  percentage points or obstruction above 30%. Check whether each outcome
  is certain or undecidable under all valid completions. The model calls
  for an image share one truth. Their count is distinct from the number
  of camera exposures. Do not substitute a vote, confidence score or
  unlabeled area for human truth.

### Check obstruction and abstention on the fit episodes

The [patch audit](../eval/coc_local_obstruction.md) distinguishes locating
some obscured pixels from recognizing when a camera is unusable.
The [interval ranking and glare checks](../eval/coc_obstruction_order.md)
compare routes, training cutoffs and matched warning counts.
The [cold-start replay](../eval/coc_cold_start.md) removes all history
and checks single-frame reports and the cost of requiring every model
to permit a number. The [reader audit](../eval/coc_peer_audit.md) measures
where multiple readers made the same mistake on concealed labels.

### Review the 18 exposures that can change the three-approval comparison

Run `ml.eval.coc_decisive` from the repository root on node01 with the
COC environment. It verifies the quorum replay, fitting roster, camera
area, survey counts and both photographs. These targets can change the
difference in bad reports. Other images can still have uncertain individual
outcomes. Choose a new run ID and keep the outputs separate from readers.

```bash
root=/scratch/achernar_ml_runs/achernar-coc-runs
run=$(python3 -m ml.run_storage coc "$new_run_id") || exit 1
args=(
  --replay "$root/ibr111-quorum-20261228T223928Z/result.json"
  --human "$root/ibr111-cold-start-20261228T223115Z/fit-assets"
  --history "$root/legacy-ibr78/ibr94-source"
  --database /scratch/achernar-ibr78/public/lenghu_sky8_bulk/pairs.sqlite3
)
python -m ml.eval.coc_decisive editor "${args[@]}" --out "$run/editor"
python -m ml.eval.coc_decisive prepare "${args[@]}" --out "$run/sky"
python -m ml.eval.coc_decisive visibility "${args[@]}" --out "$run/visibility"
```

Give a fresh reviewer only a copy of the editor directory. Open
`review.html` offline. Compare both exposures and mark the current
one, leaving uncertainty blank. Export JSON before closing. Existing
labels, gap locations, suggestions, predictions and source identifiers
stay out of the packet. The scorer checks marks on concealed labels
and uses only marks in survey gaps for the conditional counts.

For a separate sensitivity study, give two isolated readers individual
copies of `sky` and two others copies of `visibility`. Follow the supplied
`protocol.txt` for each task. Preserve exact inputs and returns and verify
each packet against its source. The two tasks use different image orders.

```bash
python -m ml.eval.coc_decisive score "${args[@]}" --manual "$operator_export" \
  --out "$run/manual.json"
python -m ml.eval.coc_decisive score "${args[@]}" --readers "$sky_a" "$sky_b" \
  --visibility "$visible_a" "$visible_b" --out "$run/combined.json"
```

Each reader argument names a proposals JSON file. Omit `--visibility` for
sky labels alone. Each pair must agree confidently throughout a 7×7 window.
Contradictions between pairs remain open. Visibility alone does not imply
clear sky. `summary` assumes the proposals are correct. `screened` keeps
frames with nonempty, error-free overlap in each task. `both_classes`
also requires visible and obstructed examples in each overlap. These
post-hoc sensitivity checks cannot certify gaps or authorize training.

`bad_delta` counts single-frame bad reports minus those using verified
history when available. Abstaining contributes zero bad and zero good.
`minimum_retractions` gives the smallest number of provisional pixel
labels to reopen to permit each difference on a frame. The scorer
preserves the published labels and tests both methods on the same
physical sky with exact integer cutoffs.

### Review the three extra single-frame reports in longer sequences

Reuse `root`, `args` and a fresh `run` from the previous example on node01.
The frozen development study includes six earlier and six later public
exposures for each target. The verifier checks all 39 original JPEGs,
the sequence order, development dates, camera masks and the immediate
predecessors used in the replay. The center image uses the original
survey grid. Later images are for retrospective review only.

```bash
study="$root/ibr120-adjacent-20261229T205500Z"
python -m ml.eval.coc_adjacent "${args[@]}" --study "$study" --out "$run/adjacent.json"
python -m ml.eval.coc_adjacent "${args[@]}" --study "$study" --editor --out "$run/blind"
```

Give an independent reviewer only the `blind` directory. In `review.html`
the numbered buttons select read-only neighbors. Choose **Target** to
mark the central exposure. Leave ambiguous regions empty. Save the JSON
export and score it separately with the same images and replay.

```bash
python -m ml.eval.coc_adjacent "${args[@]}" --study "$study" \
  --manual "$operator_export" --out "$run/manual-adjacent.json"
```

The separate `viewer/index.html` in the study reveals the survey and
predictions. Compare `pair` with `series` to see how the same readers
changed their marks. `conditional` accepts the two pairs' nonconflicting
proposals. `intersection` requires agreement from all four readers.
`strict` retains the original survey uncertainty unless each task was
error-free on examples of both visible and blocked regions. The other
15 influential images retain survey uncertainty throughout. Do not
transfer earlier labels to a target or use these drafts for training.

### Plan a paired comparison on fresh nights

Use [the paired evaluation protocol](paired-evaluation.md) to separate
estimator error from the effects of reporting gates, replay whole
development groups, check archival overlap and plan statistical power.
The rehearsal timetable is development metadata only.

### Probe frozen models on external cameras

These commands measure transfer before reporting checks. They leave the
registered camera list and operational history rules unchanged. The RGB
model decides obstruction for both sky classifiers. Each seed supplies one
cloud fraction inside a centered disk of radius 48 on the 128 grid. Combine
the three fractions by median only if every denominator is nonzero. The
disks with radii 40 and 56 are sensitivity checks. None is a camera mask
approved for reports.

Run in a fresh COC directory under the [node01 storage policy](../README.md#experiment-storage).
Use the COC Python environment with Pillow, PyTorch and NumPy. TREx import
also uses h5py 3.14. Keep the private inputs separate from reports.

#### KHOnet2026

Use the [Partamies and Syrjäsuo classification archive](https://zenodo.org/records/19653026)
and the pinned IBR-122 index. The archive is a collection of individual,
selected images. Never pair adjacent TAR members or interpret an image
class as a cloud percentage. The standard full-fit E4 cosine and E8
weighted current controls share the original obstruction decisions.
Score the primary no-aurora stratum first. The label audit excludes both
copies of each contradictory image before running the model.

```bash
root=/scratch/achernar_ml_runs/achernar-coc-runs
legacy="$root/legacy-ibr78"
archive="$root/ibr122-archives-20261230T013312Z"
run=$(python3 -m ml.run_storage coc "$new_run_id" --minimum-gib 2)
for seed in 17 18 19; do
  python -m ml.eval.coc_kho --legacy "$legacy" --archive "$archive" \
    --seed "$seed" --out "$run/kho/$seed"
done
python -m ml.eval.coc_kho_score --archive "$archive" --predictions "$run/kho" \
  --out "$run/kho-summary.json"
```

AUROC measures how often a cloudy image ranks above a clear image with half
credit for ties. A majority-cloud decision uses strictly more than 50% of
the visible disk. That cutoff is descriptive and was never fitted to these
labels. The bootstrap resamples filename dates within each stratum. Dates
can share weather. Report missing scores alongside common-cohort metrics.

#### Diagnose transfer of the single-frame correction

Use the preceding KHOnet run as `previous`, or point it at the frozen
IBR-123 counts. Use a fresh directory with at least 8 GiB available. The
float32 cache contains per-image features and logits and stays on node01.

```bash
previous="$root/ibr123-external-20261230T015129Z/kho"
fit="$root/ibr111-cold-start-20261228T223115Z/fit-assets"
common=(--archive "$archive" --previous "$previous" --legacy "$legacy")
for seed in 17 18 19; do
  python -m ml.eval.coc_kho_inputs "${common[@]}" --seed "$seed" --out "$run/cache"
done
for seed in 17 18 19; do
  python -m ml.eval.coc_kho_intervention "${common[@]}" --seed "$seed" \
    --inputs "$run/cache" --out "$run/probes"
done
python -m ml.eval.coc_kho_diagnosis "${common[@]}" --inputs "$run/cache" \
  --probes "$run/probes" --fit "$fit" --out "$run/diagnosis.json"
```

The diagnostic requires the complete no-aurora cohort and reproduces
the original visibility and both reference cloud counts for every seed.
Compare equal and inverse-square-root loss weights, heads trained on
scores alone and heads trained on predictions from held-out episodes.
The latter change the distribution of training scores as well as their
relationship to the full model used at inference.

The remaining comparisons change only the weighted correction branch.
The additive decomposition starts at training-mean appearance, then
restores brightness with its neighborhood mean, color differences, and
spatial detail with its local RMS in all six orders. It averages each
group's effect on the ensemble fraction over those orders. The starting
score includes the original logits, the residual head's response to those
logits and its bias. Individual feature substitutions can be physically
inconsistent. Use them to understand the model's response. Avoid treating
them as camera calibrations or adding the separate one-at-a-time effects.

`fit_range` compares per-image aperture means with the 5th and 95th
percentiles of the paired fitting images. Its five original-score bins end
at 10%, 20%, 30%, 40% and 50%, including the upper endpoint and assigning
zero to the first bin. Ranges are descriptive. Whole-image labels cannot
validate pixel fractions. The paired date intervals are exploratory.

#### TREx RGB

Use the [University of Calgary TREx RGB archive](https://data.phys.ucalgary.ca/data/datasets/trex_rgb.html)
for private research under its [data policy](https://data.phys.ucalgary.ca/data/data_policy.html).
Do not distribute the recordings, derived images or reviewer panels. The
importer accepts stream0-relative paths and local HDF5 files by basename.
The downstream pilot requires the exact ordered manifest. Preserve nominal
slots, UTC gaps and the full RGB samples. Do not use provider predictions.

```bash
source_run="$root/ibr123-external-20261230T015129Z"
python -m ml.eval.coc_trex "$source_run/trex/raw" "$source_run/trex/archive-paths-v2.txt" "$run/pilot"
python -m ml.eval.coc_trex_replay --pilot "$run/pilot" --legacy "$legacy" --out "$run/trex.json"
python -m ml.eval.coc_trex_cadence --pilot "$run/pilot" --legacy "$legacy" \
  --reference "$run/trex.json" --out "$run/cadence.json"
```

Read `immediate` for adjacent candidates. The 20-minute experiment pairs
the same nominal second in two separately sampled minutes. It cannot supply
the live predecessor. Compare the two lags on `same_targets` only. Changes
between estimates, including deliberate age or duplicate interventions,
cannot establish which is more accurate.

#### Separate TREx image change from timing

The following private checks use the archived IBR-123 pilot and its exact
frozen replay. The matched study adds six official stream0 minutes. The
original and matched source hashes, private roster and scripts are in the
IBR-124 run. The native change probe uses SciPy in addition to the COC
environment. Use the same HDF5 and image libraries to reproduce pinned
provenance and PNG digests.

```bash
study="$root/ibr124-mechanisms-20261230T031159Z"
prior="$root/ibr123-external-20261230T015129Z/verified"
pilot="$prior/pilot"
ref="$prior/trex-metrics.json"
registered="$root/ibr104-registered/replay.json"
database=/scratch/achernar-ibr78/public/lenghu_sky8_bulk/pairs.sqlite3
fit_args=(--legacy "$legacy" --fit "$fit" --registered "$registered")
python -m ml.eval.coc_trex_duplicates --pilot "$pilot" --reference "$ref" --out "$run/duplicates.json"
python -m ml.eval.coc_trex_timing "${fit_args[@]}" --pilot "$pilot" --reference "$ref" \
  --out "$run/timing.json"
python -m ml.eval.coc_trex_matched "${fit_args[@]}" --pilot "$pilot" --prior "$ref" \
  --raw "$study/matched/raw" --roster "$study/matched/sources.txt" --out "$run/matched"
python -m ml.eval.coc_trex_blockers --pilot "$pilot" --matched-pilot "$run/matched/pilot" \
  --timing-receipt "$run/timing.json" --matched-receipt "$run/matched/matched.json" \
  --frozen-replay "$ref" --out "$run/blockers.json"
python -m ml.eval.coc_cadence_source "${fit_args[@]}" --database "$database" \
  --out "$run/cadence-source.json"
```

Keep acquisition identity, visual similarity and alignment separate.
The native probe measures coherent changes after a bounded gain, offset
and shift fit. Local gain changes can also trigger it. The blocker audit
evaluates every frozen image check even when the first one fails. Counts
with a check omitted measure overlap between failure reasons only.

For adjacent candidates the timing probe also requires two fitting
episodes within three seconds of the actual age. The development audit
excludes the query episode. It checks a wider 15-second window separately.
Missing, rejected or unsupported history selects the current-only diagnostic.
No TREx camera is registered to issue a report.

The matched experiment compares the exact slots 112 and 400 acquisitions
before each target using recorded UTC times. Cross the two histories
with their two elapsed times to distinguish clock effects from pixel
effects. Never bridge a gap or substitute a clock in the live path.
The source check compares training-sample label mix by recorded hour and
cadence, then varies only elapsed time on held-out development episodes.
The recorded clock has no verified time zone. Neither clock experiment
establishes accuracy.

#### Clock ablation, bounded correction and native alignment

Use the same private inputs and environment as above, including SciPy.
Run from the repository root on node01. Use a fresh study directory and
keep all crops, fitted heads and per-image decisions on the node. These
commands use the development fit assets, frozen public-camera files and
previously published trial receipts. They need no reserved labels.

```bash
set -e
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
root=/scratch/achernar_ml_runs/achernar-coc-runs
run=$(python -m ml.run_storage coc "$new_run_id" --minimum-gib 2)
legacy="$root/legacy-ibr78"
fit="$root/ibr111-cold-start-20261228T223115Z/fit-assets"
registered="$root/ibr104-registered/replay.json"
database=/scratch/achernar-ibr78/public/lenghu_sky8_bulk/pairs.sqlite3
source_run="$root/ibr123-external-20261230T015129Z"
study="$root/ibr124-mechanisms-20261230T031159Z"
archive="$root/ibr122-archives-20261230T013312Z"
common=(--legacy "$legacy" --fit "$fit" --registered "$registered" --database "$database")
mkdir "$run"/{transfer,verified,joint,temporal}
for seed in 17 18 19; do
  transfer=(--legacy "$legacy" --seed "$seed" --out "$run/transfer/$seed")
  mkdir "$run/transfer/$seed"
  python -m ml.eval.coc_transfer_correction "${transfer[@]}" development --human "$fit"
  python -m ml.eval.coc_transfer_correction "${transfer[@]}" external --archive "$archive" \
    --previous "$source_run/kho" --inputs "$study/kho/cache"
  python -m ml.train.coc_noage "${common[@]}" --seed "$seed" --out "$run/temporal/$seed/full"
  for fold in 0 1 2 3 4; do
    args=("${common[@]}" --seed "$seed" --fold "$fold")
    python -m ml.train.coc_noage "${args[@]}" --out "$run/temporal/$seed/$fold"
    python -m ml.eval.coc_noage_replay "${args[@]}" --models "$run/temporal" \
      --out "$run/verified/$seed-$fold.json"
    python -m ml.eval.coc_noage_joint "${args[@]}" --models "$run/temporal" \
      --corrections "$run/transfer" --out "$run/joint/$seed-$fold.json"
  done
done
python -m ml.eval.coc_noage_score --registered "$registered" \
  --screen "$root/ibr104-registered/texture.json" \
  --decisions "$root/ibr111-cold-start-20261228T223115Z/checked/rows.json" \
  --survey "$root/ibr111-quorum-20261228T223928Z/result.json" \
  --models "$run/temporal" --predictions "$run/verified" --joint "$run/joint" \
  --corrections "$run/transfer" --out "$run/combined.json"
python -m ml.eval.coc_transfer_summary --run "$run/transfer" --out "$run/correction.json"
python -m ml.eval.coc_transfer_tradeoffs --folder "$run/transfer" --out "$run/tradeoffs.json"
```

Each temporal fit has a matched clock-aware control. Initialization,
training pixels and optimization are identical. The new head discards
elapsed time before normalization and at inference. Timing, identity,
duplicate and geometry checks still determine eligibility. Appearance
can still correlate with cadence. The duplicate prior is a sensitivity
control only. The paired replay changes only verified histories. The joint
replay also replaces the fallback and the comparator used for disagreement
warnings. Both require the original RGB visibility decisions and reproduce
the archived three-seed approvals before evaluating new policies.

The bounded correction sees two logit margins. Its change to the
cloud-minus-clear score is at most 0.5. Each outer development fold gets
a separate fit from predictions that exclude both the evaluated fold
and the fold contributing each training sample. The full external head
uses pooled out-of-fold scores. Distinguish native labeled pixels, the
128-pixel square training grid, the registered camera aperture and the
KHOnet image-level majority diagnostic. The matched error counts in the
ROC comparison can use different cutoffs. They cannot establish a new
operating point. Error bounds reflect missing annotations, while bootstrap
intervals describe variation across groups.

```bash
python -m ml.eval.coc_trex_noage --pilot "$source_run/verified/pilot" \
  --matched-pilot "$study/matched/verified/pilot" --timing-receipt "$study/timing/verified-timing.json" \
  --matched-receipt "$study/matched/verified/matched.json" \
  --frozen-replay "$source_run/verified/trex-metrics.json" --legacy "$legacy" --fit "$fit" \
  --registered "$registered" --noage-runs "$run/temporal" --out "$run/temporal-external.json"
python -m ml.eval.coc_trex_alignment_pilot --prior "$source_run" --study "$study" \
  --out "$run/alignment.json"
python -m ml.eval.coc_trex_tracks_pilot --prior "$source_run" --study "$study" \
  --reference "$run/alignment.json" --out "$run/tracks.json"
python -m ml.eval.coc_trex_tracked_response --tracks "$run/tracks.json" \
  --replay "$run/temporal-external.json" --out "$run/response.json"
# The cross-site replay uses the original Gillam receipt as an equality check.
original="$root/ibr126-noage-20261230T041213Z/tracks/result.json"
python -m ml.eval.coc_trex_track_sites --prior "$source_run" --study "$study" \
  --reference "$run/alignment.json" --gillam "$original" --out "$run/sites"
```

Native alignment separates camera-fixed structures near the rim from
points that move with the sky under the dated station skymap. Four-epoch
tracks must agree on disjoint even and odd stacks and on the exact four
exposures. The stacks include neighboring frames, can overlap between
targets and can use later exposures. This is a retrospective diagnostic.
The exact check is correlated with one stack. The response analysis
requires matching input digests, IDs and measured ages. It measures
sensitivity to image changes on one station-night. It supplies no truth
labels, registration, live predecessor or permission to issue a report.

#### Calibrate the confidence of the bounded single-frame correction

Use the node01 variables and environment from the clock ablation. Allocate
a fresh output directory. The source receipts intentionally pin the
reviewed development models and data. In these receipts
`calibration_used=false` refers to the reserved calibration **split**.
All confidence maps below are fitted from development predictions.

```bash
prior="$root/ibr126-noage-20261230T041213Z"
trial="$root/ibr127-calibration-20261230T045244Z"
out=$(python -m ml.run_storage coc "$new_run_id" --minimum-gib 2)
mkdir "$out"/{banks,fits,replay}
for seed in 17 18 19; do
  python -m ml.train.coc_calibration_bank --fit "$fit" --legacy "$legacy" \
    --prior "$prior" --seed "$seed" --out "$out/banks/$seed"
  python -m ml.train.coc_margin_calibration --fit "$fit" --prior "$prior" \
    --seed "$seed" --banks "$out/banks" --out "$out/fits/$seed/calibration.json"
  python -m ml.eval.coc_calibration_replay "${common[@]}" --prior "$prior" \
    --banks "$out/banks" --fits "$out/fits" --seed "$seed" --out "$out/replay/$seed.json"
done
python -m ml.eval.coc_calibration_summary --registered "$registered" \
  --screen "$root/ibr104-registered/texture.json" --prior "$prior" \
  --predictions "$out/replay" --fits "$out/fits" --out "$out/calibration.json"
```

For each outer fold, score a donor fold with the RGB checkpoint that
omitted both folds. Split the donor by whole episodes, fit the adjustment
on one half and score the other, then swap. These inner adjustments use
fewer episodes than the frozen head used to evaluate the outer fold.
The full external fit instead uses the actual out-of-fold development
scores. The positive slope rescales the bounded cloud-minus-clear log odds
and preserves ties. Adding an intercept is a separate sensitivity test.
The maps minimize binary log loss, weighting episodes equally, then
eligible images and sampled pixels equally within each image. Neither
method relearns obstruction, temporal prediction or the release criteria.

Compare Brier score and log loss on the intersection of human-labeled
sky and RGB-visible pixels. Use paired episode resampling, with seeds
averaged within each exposure. Ten-bin calibration error is descriptive.
The report comparison uses the original partial-label bounds. Matched
counts rank approved images by worst-seed uncertainty and can select
different images. The private KHOnet replay pins the external-only fits
before target scoring. Their parameters must match the full trial.
From `$trial`, run `bash transfer/run.sh new_kho_output` with a fresh
directory name. KHOnet labels support an image-level diagnostic only.

#### Compare optical evidence on dim TREx nights

Use private [TREx RGB](https://data.phys.ucalgary.ca/data/datasets/trex_rgb.html)
minutes under the [UCalgary data policy](https://data.phys.ucalgary.ca/data/data_policy.html).
The signed roster covers four additional dates per station at offsets
of ±14 and ±28 days. Keep unavailable dates in the schedule. The optional
absolute-pointing probes (`coc_trex_weak_sky`, `coc_trex_weak_exposures`,
`coc_trex_weak_gillam`) use Astropy with offline Earth orientation tables
and the pinned [Hipparcos](https://vizier.cfa.harvard.edu/viz-bin/VizieR?-source=I/239/hip_main)
selection. Check the Gillam positive control before interpreting a miss.

```bash
windows="$trial/windows"
for camera in atha_rgb-07 rabb_rgb-06; do
  python -m ml.eval.coc_trex_offset_nights --root "$windows" --camera "$camera" \
    --pilot-root "$source_run" --study "$study" --out "$out/$camera.json"
done
sites=(--prior "$source_run" --study "$study")
python -m ml.eval.coc_trex_weak_differential "${sites[@]}" --out "$out/field.json"
python -m ml.eval.coc_trex_weak_offset_nights "${sites[@]}" --root "$windows" --out "$out/offset-field.json"
python -m ml.eval.coc_trex_rim_pilot "${sites[@]}" --reference "$prior/alignment/result.json" \
  --out "$out/periphery.json"
python -m ml.eval.coc_trex_rim_nights "${sites[@]}" --root "$windows" --out "$out/offset-rim.json"
for cohort in pilots atha_rgb-07 rabb_rgb-06; do
  python -m ml.eval.coc_trex_direct_motion "${sites[@]}" --root "$windows" \
    --cohort "$cohort" --out "$out/direct-$cohort.json"
done
```

Separate the evidence for moving sky and fixed optics. Differencing
disjoint stacks suppresses stationary detector texture. A peak at the
predicted motion across a field does not identify individual stars.
The individual-exposure diagnostic uses distinct auxiliary means from
06:01 and 06:03 UTC and repeats with them exchanged. Require both lags on
the same target and check duplicate, wrong-epoch and translation controls.
Peripheral correlation must survive readout-only controls and show a
repeatable response to illumination. Shared frames, overlapping stacks
and later exposures limit all these tests to retrospective diagnostics.
Keep the original duplicate and timing checks and single-frame fallback.

#### Independent reader packets

```bash
fit="$root/ibr111-cold-start-20261228T223115Z/fit-assets"
python -m ml.eval.coc_trex_review --pilot "$run/pilot" --train "$fit" --out "$run/review"
python -m ml.eval.coc_trex_review --pilot "$run/pilot" --train "$fit" \
  --history "$legacy/ibr94-source" --out "$run/enhanced"
python -m ml.eval.coc_trex_votes --packets "$run/review" --readings "$source_run/readings" \
  --out "$run/basic-votes.json"
python -m ml.eval.coc_trex_votes --packets "$run/enhanced" --readings "$source_run/enhanced-readings" \
  --out "$run/enhanced-votes.json"
```

For a fresh read, give each reader only the six JPEG panels in their own
subdirectory. Keep `private.json`, model outputs, other readings and site
metadata hidden. Use fresh readers for each display condition. The control
camera and context are distinguishable, so the controls can reveal mistakes
but cannot certify accuracy on TREx. Only the review path may show later
images or display-adjusted stacks. The native current view stays at left.
In the enhanced panel the ring locations refer to the minute average.

Collect one JSON object per reader named `sky-a.json`, `sky-b.json`,
`visibility-a.json` and `visibility-b.json`. Keys are two-digit row IDs
01–24. Each value has nine marks in row-major order. Sky readers use S for
clear, C for cloudy, and ? for uncertain or obscured. Visibility readers
use V for sky (including cloud), B for blocked, and ? for uncertain.
Disagreement or an inconsistent repeat leaves the point unresolved.
Review the control confusion counts and repeated readings before using the
proposals to prioritize human review. Never turn these sparse marks into
pixel masks, training targets or confirmation labels.

### Audit suggestion quality and decide where another review helps

Use the frozen two-pass records and checksums from the 50-image campaign.
The spatial test requires the original data directory, both independently recorded audit
digests embedded in the test and the frozen proposals. Keep the outputs
away from the readers. Use a new directory for `run`.

```bash
frozen="$root/ibr104-review2"
python -m ml.eval.coc_review_spatial --audit "$audit" --work "$frozen/work" \
  --history "$history" --out "$run/spatial.json"
python -m ml.eval.coc_review_value --verification "$frozen/score/verification.json" \
  --verification-sha256 0cfe0fdfcb5f9f2f387319c6ce69f2ba4f87b6b4f843ffa857557ec226e3f275 \
  --priority "$audit/priority.csv" --joint "$frozen/joint.json" \
  --warnings "$frozen/veto.json" --out "$run/value.json"
```

The spatial audit hides a half or quadrant of each frame. The editor's
copy rule can consult only known labels outside that region and a 16-pixel
buffer. Each partition scores each known camera pixel once. Compare
coverage, class recall including abstentions, errors by observing episode
and conditional accuracy. These are overlapping development checks on an
already inspected population. They cannot certify unknown pixels or
justify automatic copying.

The value calculation separates the first 50, the remaining 198 and
development images outside the original list. It ranks complete images
by the largest possible reduction in the width of temporal minus
current-frame MAE, with original reporting decisions and episode weights
fixed. It separately counts reports whose error or obstruction status is
still uncertain. Even identical forecasts can be wrong. An image with no
effect on the difference can therefore matter for evaluating whether a
forecast should have been released. Protected pixels can prevent the
maximum possible reduction. A score near zero within 1e-9 percentage
points is treated as rounding residue.

### Reproduce the public development annotation campaign

The queue contains 248 LenghuSky-8 development exposures. Each reader
sees the current frame, an earlier capture and a subset of the original
survey labels. Time order does not establish registration. Check the
horizon, orientation, field of view and fixed marks before interpreting
an earlier exposure. Use the current image alone when necessary. The
separate reporting rule can veto history even when an earlier image is
useful to a visual reviewer.

Use a new SSD run for each replay. The archived `ibr108-swarm` directory
provides `audit/`, the anonymized reader materials in `packet/readers/`,
raw drawings and arbitration in `packet/returns/`, the assignment and
renderer hashes, and the two sealed JSON records. Keep its files intact.
No command below writes into the original review or into a survey mask.
Use the COC Python environment. The spatial comparison and atlas also
use SciPy from `ml/requirements-public-data.lock.txt`.

```bash
set -euo pipefail
root=/scratch/achernar_ml_runs/achernar-coc-runs
ref="$root/ibr108-swarm"
name="ibr108-replay-$(date -u +%Y%m%dT%H%M%SZ)"
out=$(python3 -m ml.run_storage coc "$name")
history="$root/legacy-ibr78/ibr94-source"
policy="$root/ibr104-review2"
common=(--packet "$ref/packet" --audit "$ref/audit" --history "$history")
inputs=("${common[@]}" --runs "$root/legacy-ibr78/ibr100" --policy "$policy")
python -m ml.eval.coc_anchored_inputs --audit "$ref/audit" --history "$history" --output "$out/inputs"
cmp "$ref/packet/inputs.json" "$out/inputs/inputs.json"
(cd "$ref" && sha256sum --quiet -c reader-inputs.sha256)

python -m ml.eval.coc_swarm seal --packet "$ref/packet" --count 50 --output "$out/sealed-50.json"
python -m ml.eval.coc_swarm seal --packet "$ref/packet" --count 248 \
  --pilot "$out/sealed-50.json" --output "$out/sealed-248.json"
for n in 50 248
do
  cmp "$ref/sealed-$n.json" "$out/sealed-$n.json"
  python -m ml.eval.coc_swarm_score "${inputs[@]}" --sealed "$out/sealed-$n.json" \
    --sha256 "$(sha256sum "$ref/sealed-$n.json" | cut -d' ' -f1)" --output "$out/study$n"
  cmp "$ref/study$n/summary.json" "$out/study$n/summary.json"
done

study=$(sha256sum "$ref/study248/summary.json" | cut -d' ' -f1)
pilot=$(sha256sum "$ref/study50/summary.json" | cut -d' ' -f1)
python -m ml.eval.coc_swarm_transfer "${inputs[@]}" --previous "$policy/work" \
  --study "$out/study248" --sha256 "$study" --output "$out/transfer"
cmp "$ref/transfer248/transfer.json" "$out/transfer/transfer.json"
python -m ml.eval.coc_swarm_view "${common[@]}" --policy "$policy" \
  --runs "$root/legacy-ibr78/ibr100" \
  --study "$out/study248" --sha256 "$study" --pilot "$out/study50" --pilot-sha256 "$pilot" \
  --transfer "$out/transfer" --transfer-sha256 "$(sha256sum "$ref/transfer248/transfer.json" | cut -d' ' -f1)" \
  --output "$out/atlas"
(cd "$out/atlas" && sha256sum --quiet -c SHA256SUMS)
```

The byte comparisons assume the archived code and dependency versions.
Open `atlas/index.html` offline. `download/sky-review.zip` contains the
machine suggestions, counts, decisions and provenance. Only the local
atlas includes photographs. The exports use the development draft schema.
They grant no human, training, acceptance or live-report status.
The two additional JSON files `matched_complete` and `matched_supported`
contain only the subsets that passed the exploratory nearest-label check.
Keep them separate from the nine original layers. The seal binds the
files it read. The independent browser replay in the run directory
checks correspondence between source photos, drawings, rendered reader
cards and vote maps.

Use `np.load("proposals.npz", allow_pickle=False)` on the NumPy export.
Arrays `complete`, `supported` and `strict` have shape (images, 512, 512).
Join by `public_id` and check `rank`, `revision` and `training_approved`.
Clear, cloud and obstruction are 0, 1 and 2. A value of 255 means no
proposal, including existing survey labels, protected pixels, positions
outside the camera or abstentions. Never interpret that value as clear.

For a new reading of the **same** archived inputs, copy only the reader
materials, rules, assignment text and renderer files into a fresh tree.
Reuse the exact manifest and its directory layout. Keep the survey
references outside reviewer access. Do not show any reader priority
ranks, sealed work, previous scores or the post-review atlas. The
original resolution is 512 × 512. Group 0 covers the first 50 and
groups 1 through 6 have 33 exposures each. Readers a, b and c work in
separate sessions. After all three write their group files, run
`python -m ml.eval.coc_swarm prepare --packet "$work/packet" --group "$g" --instructions "$work/adjudicate.txt"`.
The archived `votes.cjs` renders the three categorical planes and
disagreement panel with Playwright using `SWARM_ROOT="$work"` and the
group number as the first argument. Give each assigned adjudicator
its own votes, source cards and notes. It can start from a reader's
drawing, amend it or draw a new one. A fourth review with access to
the earlier maps does not count as an independent vote. Freeze and
score the pilot before deciding whether to extend. Use freshly issued
checksums for a new set of drawings. The byte comparisons above apply
only to a replay of the archived decisions.

One hash-selected quadrant per observing episode is withheld from
every reader. An additional 16-pixel margin separates its test pixels
from displayed labels. The full interpretation includes guesses.
Supported interiors require a confident adjudicator, at least two
confident matching first readers and no confident opposition. Strict
interiors require four confident matches. Both apply a 7 × 7 minimum
filter per class and clip to eligible pixels. A check against the nearest
visible survey label is an exploratory veto only. On the same controls
compare it to the unfiltered decisions, the earlier blind protocols and
the nearest class alone. Accuracy on these conservative survey regions
cannot identify error on unmarked pixels.

The separate recovery test in the atlas withholds just the concealed
survey labels from the original camera counts. It scores the rest of
the survey, including the buffer unseen by readers, as fixed. It then
compares replacing withheld cells with reviewer predictions versus the
published classes on the exact same subset. It sums the inward movement
of endpoints by frame so that errors in opposite directions cannot cancel.
The same procedure allows up to 5% or 10% errors per frame. Images without
displayed visible sky or concealed controls keep their original counts.
No genuinely missing pixel is filled in this check.

The error comparison fixes camera geometry, reporting decisions, episode
weights and one latent truth across all seeds. The pixel budget permits
up to the specified fraction of suggestions to be wrong in **each** image.
The episode check restores all unknowns on the most influential dates
without dropping their predictions. Neither test supplies a probability
of model superiority. The original survey-only range remains authoritative.

## Transfer across the public camera eras (E9)

Use the original E8 history directory, its read-only pairing database,
the frozen E4 split manifest and only the 645 eligible fitting targets.
The metadata roster also identifies the validation timestamps for
checking unique predecessor ownership. These experiments never score
the validation, calibration or final partitions.

```sh
set -e
e9=/path/to/new-era-run
for seed in 17 18 19
do
  for fold in 0 1 2 3 4
  do
    for era in before_geometry_change after_geometry_change
    do
      for option in '' --replay
      do
        python -m ml.train.coc_era --human "$human" --database "$db" \
          --source "$source" --runs "$e9" --seed "$seed" --fold "$fold" \
          --era "$era" $option
      done
    done
  done
done
python -m ml.eval.coc_era_transfer --human "$human" --source "$source" --runs "$e9"
```

Each fit omits one E8 fold across both eras. Use every remaining later-era
image or an equally large set of earlier images chosen in complete
episodes. A fixed hash order and subset sum select those episodes without
looking at predictions or class counts. The original E8 folds were
stratified. The number of eligible previous exposures, episodes and
annotated pixels can still differ between fits.

Both training origins predict the same omitted images. In `transfer.json`,
`within` means the training and evaluation eras coincide. `transfer` uses
the opposite era. Check earlier training on later targets first. The
primary contrast compares `routed_weighted_temporal` with
`routed_weighted_current`, preserving each fit's original obstruction
mask in both arms. Require cloud IoU gains on all seeds, a positive lower
paired 95% bound and no reduction in pooled cloud recall. Both directions
must pass for evidence of two-way transfer. The interaction subtracts
the within-era gain from the transfer gain using the same sampled
episodes. Inspect the free obstruction predictions separately.

These are timestamp and publisher mask regimes. Camera geometry, season,
sky, year and annotation coverage can change together. Training folds
overlap. No result here measures whole-camera accuracy or R50 transfer.

## Explicit teacher ablation

Start this comparison after freezing the available bulk intake/index revision.
Do not rebuild its SQLite pairing index while a downloader/finalizer or
training job is using it. A teacher root must contain `pairs.sqlite3`, the
producer geometry masks, the adapter manifest, and checksum-verified source
TARs. A complete intake is preferable when comparing reproducible subsets;
if using a partial intake, name and preserve that revision explicitly.

Keep the human partitions, architecture, resolution, seed and optimizer setup
the same as the human-only comparison. These teacher settings are a bounded
experimental configuration, not validated optimal hyperparameters:

```sh
"$COC_PYTHON" -m ml.train.train_cloud_segmentation \
  --human-root ml/data/public/lenghu_sky8_human \
  --output ml/checkpoints/coc/human-teacher-tiny-experiment01 \
  --variant tiny --size 128 --epochs 12 --batch-size 16 \
  --learning-rate 0.001 --seed 17 --device cpu --threads 4 \
  --teacher-root ml/data/public/lenghu_sky8_bulk \
  --teacher-limit 4096 --teacher-weight 0.25 \
  --teacher-temperature 2 --teacher-confidence 0.8
```

`--teacher-limit` bounds the selected candidate pool. Selection hashes the seed
and sample ID across the available release rather than taking a chronological
prefix; the run preserves `teacher_selected_ids.json` and its digest. One
teacher batch accompanies each human batch, restarting the teacher iterator
if exhausted. A selected pool member is not guaranteed to be visited every
epoch, or at all in a short run. Keep the pool and dataset revision fixed for a
comparison; expanding a partial intake can change the selected pool.

Teacher candidates exclude human validation/test filename dates and adjacent
dates. Each loaded teacher image is also rejected if its decoded RGB hash
duplicates a human holdout. That lazy check does not constitute a completed
exact-duplicate audit of every unvisited pool member. The teacher loss uses
only producer-content pixels meeting its softmax selection threshold, aligns
student logits to the 64×64 teacher grid, and keeps teacher tensors detached.
Teacher confidence is uncalibrated; logits remain model-derived supervision
rather than additional human truth. No teacher-derived targets enter the human
validation metrics. Increase the pool only to answer a named validation
residual, using the same human-only comparison.

For an already started candidate, the finite finalizer waits for `quality.json`,
checks the matched experiment and bound artifacts, exports with the full
validation parity check, and writes a descriptive comparison. It exits after
completion, an error or the bounded wait; it does not schedule another run or
promote a model. Use fresh bundle/report paths:

```sh
"$COC_PYTHON" -m ml.pipelines.finalize_coc_experiment \
  --baseline ml/checkpoints/coc/human-tiny-v1 \
  --candidate ml/checkpoints/coc/human-teacher-tiny-v1 \
  --bundle ml/artifacts/coc/human-teacher-tiny-v1 \
  --report docs/coc-implementation-2026-10-12/teacher-comparison.json \
  --parity-image ml/data/public/lenghu_sky8_human/images/2018-05-29-02-49-49.png \
  --training-log ml/checkpoints/coc/human-teacher-tiny-v1.log
```

This instance completed and exited. Read
`ml/checkpoints/coc/human-teacher-tiny-v1-job.json` for its phase and error
details; do not launch a duplicate against its existing outputs. Use fresh
candidate, bundle and report paths to reproduce the workflow. A successful result binds the comparison
to the exported manifest. A validation gain is evidence for another research
experiment, not an operational promotion criterion.

The completed teacher-assisted run selected epoch 11. Mean IoU rose from
0.5066 to 0.6334 on the same partial human validation regions, while
contamination recall remained low at 0.4035. Its export passes all validation
logit tolerances, with one class-index change on an ignored near-tie pixel.
See the [implementation and comparison report](../../docs/coc-implementation-2026-10-12/README.md)
for per-class results, fixed previews, hashes and remaining limits.

## Evaluate without consuming the final test

The default evaluation path checks checkpoint provenance and the frozen split
revision, then evaluates validation on CPU:

```sh
"$COC_PYTHON" -m ml.eval.eval_cloud_segmentation \
  --checkpoint ml/checkpoints/coc/human-tiny-experiment01/best.pt \
  --split validation \
  --output ml/checkpoints/coc/human-tiny-experiment01/validation-recheck.json
```

Reports include labeled-pixel counts, annotated coverage, confusion matrices,
class IoU/precision/recall, balanced accuracy, episode macro metrics, and episode
and camera-era strata. Unsupported denominators yield JSON `null`. Accuracy on
these annotated regions is not whole-sky coverage accuracy, calibrated cloud
presence, thin-cloud recall or a false-pause rate. Group summaries are not
confidence intervals or proof of independent nights.

Reserve the 193-image test for a frozen final comparison. The evaluator rejects
`--split test` unless explicitly given `--allow-final-test`. Only after
architecture, transforms, thresholds and comparisons are fixed would a final
evaluation use:

```sh
"$COC_PYTHON" -m ml.eval.eval_cloud_segmentation \
  --checkpoint ml/checkpoints/coc/human-tiny-experiment01/best.pt \
  --split test --allow-final-test \
  --output ml/checkpoints/coc/human-tiny-experiment01/frozen-final-test.json
```

Do not include this command in routine development runs. If final-test failures
guide training or threshold changes, record that the test has been consumed
and obtain fresh independent evidence before another final claim.

## Export and image inference

Export requires completed training sidecars and the bound best checkpoint. Use
a training or validation image for numerical parity, with a fresh export folder:

```sh
"$COC_PYTHON" -m ml.export.export_cloud_segmentation \
  --checkpoint ml/checkpoints/coc/human-tiny-experiment01/best.pt \
  --output ml/artifacts/coc/human-tiny-experiment01 \
  --parity-image ml/data/public/lenghu_sky8_human/images/2018-04-16-02-01-38.png
```

The ONNX graph has FP32 weights, convolutions and I/O, with FP64 centered-moment
normalization arithmetic. This mixed internal precision resolves measured
export discrepancies and is recorded explicitly. It has dynamic batch size and
fixed trained spatial size. Export checks real-image, black, white, random
batch-of-two, and every frozen validation image against PyTorch at
`atol=rtol=1e-4`. A failed comparison emits no valid bundle manifest.
The bundle includes the graph, hash-bound manifest, preprocessing/postprocessing
contracts, golden tensors, parity evidence, training metadata and validation
quality report. This research bundle is separate from daemon manifest v2 and
is not installed into the daemon.

Supply a rendered 8-bit image with EXIF orientation already applied. Preserve
the RAW original and the rendering recipe separately; linear RAW/FITS/ADU data
are not interchangeable with this model's RGB input. For a diagnostic region
summary, provide an **independently defined** camera/sky-content mask matching
the original image dimensions. Use 0 outside and 1 or 255 inside. A human cloud
annotation, the model's predicted sky, and an automatic all-image mask are not
substitutes for a reviewed valid input region.

Replace these two example paths with the rendered image and its independent ROI:

```sh
"$COC_PYTHON" -m ml.coc.predict \
  --bundle ml/artifacts/coc/human-tiny-experiment01 \
  --image /absolute/path/to/rendered-sky.png \
  --roi /absolute/path/to/camera-content-mask.png \
  --output ml/artifacts/coc/prediction-experiment01
```

Use `--checkpoint .../best.pt` instead of `--bundle ...` for PyTorch CPU
inference. Both paths write class-index `classes.png`, uncalibrated
`scores.npz`, a color `overlay.png`, and provenance/summary `prediction.json` at
the model's spatial resolution. With no ROI, maps are still produced but the
region summary abstains. Empty ROIs, uniform RGB regions, no classified sky and
contamination above the diagnostic threshold also abstain. The default contamination threshold of
0.3 is an unqualified research setting.

Cloud area within the ROI, cloud fraction among pixels classified as sky/cloud,
and contamination fraction are separate model estimates. Softmax scores do not
become calibrated whole-frame cloud probabilities. Before operational use,
the remaining work includes adjudicated local clear/thin and contamination
examples, a matched frame-level heuristic comparison, independent local
validation, calibration and runtime/input parity. Temporal hysteresis and
weather safety remain outside this network. Training and exporting a bundle
do not promote it or change any existing observing policy.

## Labelling page

The web app's `/label/coc` page replaces hand-painting the review packet's
grayscale PNGs in an image editor. A small local API reads and writes the
packet; start it from the repository root:

```sh
"$COC_PYTHON" -m ml.coc.review_server \
  --root docs/coc-domain-transfer-2026-10-20/review-packet --port 8766
```

Then open `http://127.0.0.1:5173/label/coc` on the Vite dev server. The page
calls `http://127.0.0.1:8766` unless `VITE_COC_REVIEW_URL` names another
address. The server binds 127.0.0.1 only and accepts browser requests only from
the Vite dev origins `127.0.0.1:5173` and `localhost:5173`. Its endpoints list
the records with their review state, serve a sample's native preview, read and
write its mask and region as single-channel 8-bit PNGs, and seal or reject it.

For each sample, draw the usable-sky region first, then partial labels with the
brush, polygon or lasso: sky, cloud, contamination, or the unknown eraser (255).
Class labels are painted only inside the region. Labels left outside it by a
later region edit are shown in red and block saving until they are set back to
unknown. Undo and redo cover every stroke and fill.

Every write is checked for native geometry, the integer ontology and labels
inside the region. It is written atomically and re-checked with `local_data`'s
own loader, and the previous files are restored if any check fails. The server
never writes to `images/`. Sealing calls `local_data.seal_review` with the
reviewer's name and two separate attestations. Rejecting writes an all-255
mask and an empty region, then seals with the written reason. `local_data`
requires the name and both attestations for a rejection as well. Errors from
the server or `local_data` are shown verbatim. A sealed record is read-only on
the page; to change it, reopen it as `HOW_TO_REVIEW.md` describes. The page's
"Run local_data verify" button runs the same check as the `verify` command.

The page is input-first and blinded. It loads only the native preview and the
reviewer's own mask and region, never model predictions, overlays or earlier
ordinal labels, and it never paints, fills or guesses a label. Neither the page
nor the server assigns a dataset role, approves training or starts training.

```sh
"$COC_PYTHON" -m pytest -q ml/tests/test_coc_review_server.py
cd achernar-frontend && npx vitest run src/features/coc-labeling
```
