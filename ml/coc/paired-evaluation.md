# Paired evaluation of cloud estimates and report decisions

This protocol defines an offline development rehearsal and a proposed design for
new data. The two commands below only read pinned development predictions, split
IDs and a metadata index. Neither consumes a final-test asset, trains a model,
issues a weather decision or authorizes deployment.

## Two different questions

1. **Estimator quality.** How much does a verified previous exposure change
   absolute cloud-cover error before the app decides whether to report?
2. **Operational value.** Across scheduled opportunities, does enabling history
   reduce bad reports and increase good reports? Suppressing every report
   must never qualify as an improvement.

Run both arms on the same current exposure. Use the matched current head in S.
H can use the immediate preceding exposure after identity, clock, age,
geometry, duplication, registration and response checks. Otherwise H uses the
current head. Keep the existing camera footprint, original RGB obstruction
mask, model versions, feature definitions, risk screens, vetoes and thresholds
frozen. Three approved seeds yield their median. Seeds are ensemble members,
not independent observations. Store the model and policy hashes and both
pre-veto and issued values. Never give a future frame to either model.

For numerical quality, compute both three-seed medians before any reporting
veto. Restrict the planned mechanistic comparison to verified pairs with
independently established obstruction at or below 30%. Record availability
and exclusions. This estimates the effect on that subset. Also show fallback
and all-issued comparisons. To separate effects, apply each saved release
decision to both numerical outputs, then compare release decisions on
each fixed number. These four combinations are diagnostic. Combining an
estimate with the other policy's decision must never release it to users.

## Sampling and contamination controls

The public rehearsal starts with [LenghuSky-8](https://huggingface.co/datasets/ruiyicheng/LenghuSky-8).
The frozen index already excludes validation and final-test filename dates
with a one-day buffer. Exclude every training and calibration source date
(including the unlabelled training record), also with a one-day buffer.
For the conservative inventory remove the same margins around every
historical E1/E2 teacher selection, even if it was never visited. Count
both remaining dates and overnight windows. This screen cannot rule out
unrecorded uses, duplicate content, shared weather or training by upstream
models. The human-only route does not inherit every older teacher exposure.

The rehearsal deliberately draws only from the historically exposed date
pool. Leave the stricter candidates untouched. Balance two geometry eras
and four calendar quarters with eight windows per cell. Rank windows and
images by a fixed hash, require start dates at least three days apart,
and exclude the era transition. Use four source-clock bins spanning 21:00
to 05:00, each two hours long. Preserve empty slots. Omit ambiguous
same-timestamp targets. Select one primary slot per window by an independent
hash, even if it is empty. Do not select on history validity or predictions.
The source clock is a scheduling proxy. Table 3 of [Rui et al.](https://arxiv.org/abs/2603.16429)
uses UTC+8 for background changes. The adapter does not certify individual
timestamps or astronomical darkness. The manifest proves neither local file
availability nor usable night coverage.

### Independent collection

* Start with a separate feasibility pilot of 64 new site-nights, four slots
  per night. This is a workload and variance pilot. The public planning draw
  does not count toward it. Keep local camera systems and public geometry
  regimes separate. A result on an all-sky camera cannot validate R50 data.
* Freeze the intended deployment population, camera and lens settings,
  site coordinates, synchronized clock, observing calendar and sampling
  seed before collection. Randomly schedule nights without regard to forecasts
  or scores. Define a site-night by local noon to noon, calculate the site's
  observing window with the chosen solar-altitude cutoff (proposed −12°),
  and draw one time in each quarter of that window. Store UTC and site time.
  If there is no such window the night is outside the population. Include
  cloudy nights, changing skies and aborted captures. Log timeouts and
  acquisition failures separately from model abstentions.
* Collect continuous preceding context on the normal cadence. Preserve
  dropped and misaligned history. Neither reaching back past a bad predecessor
  nor replacing missed slots is allowed. Save source hashes, predecessor
  IDs, camera/mask identifiers and every routing reason. Check raw and
  decoded duplicates, near duplicates and shared ancestors against all
  development inputs and within the new roster before scoring.
* Keep related sessions, simultaneous cameras and shared weather together.
  Inspect multi-night dependence in the pilot. Use a longer weather block if
  needed. The elementary exact test below needs one independently sampled
  primary opportunity per independent block from a common population.
  If independence is implausible, revise the block design and recompute
  power before confirmation. The balanced archival draw is not an iid sample.
* Record camera regime and season before inference. Use independent sky
  evidence for clear, broken and overcast sky, moon illumination and
  twilight, source of obstruction and severity (including the 30% boundary).
  Publish counts and uncertainty by stratum. Deliberately enriched rare
  conditions belong in a separate challenge set. Never silently pool those
  cases into the primary prevalence estimate.

## Reference workflow

Two human readers independently mark the entire active footprint as clear,
cloud, blocked or unknown. The instrument mask, clock offsets and anonymous
imagery can be shown. Hide policy outputs, score thresholds, sample rank,
previous proposals and survey masks. Permit adjacent context for review
only. A fixed scratch is blocked only where the sky cannot be judged.
Use a third blinded adjudicator for disagreements and retain uncertainty when
the evidence is insufficient. Include concealed duplicate and obstruction
controls and record per-class agreement, disagreement area, repeatability
and unresolved fraction. AI proposals and teacher logits supply no reference.

Review all scheduled captures in the pilot, including agreements and joint
abstentions. For confirmation score every primary opportunity. If costs
require subsampling the secondary frames, freeze inclusion probabilities
before scoring, retain random controls and account for weights in analysis.
Seal proposals and adjudications separately with a digest before unblinding.
Never train on the confirmation set. Do not spend the existing final split.

## Analysis contract

All stored differences are S minus H. A positive error difference favors H.
A positive good-report difference favors S. Per scheduled opportunity,

* Bad = issued and either obstruction exceeds 30% of the footprint or
  absolute visible-sky cloud error exceeds 25 percentage points. Equality
  passes. Good = issued minus bad. Abstention contributes zero to both.
* Report good, bad, coverage and abstention per 100 opportunities with
  absolute counts. Identify acquisition failures separately. Additionally
  report risk among issued estimates with its own denominator, obstruction
  recall above 30%, false cutoff rate, obstruction IoU and conditional
  cloud MAE. A method with zero qualifying cases has an undefined rate.
* One unknown sky applies to both arms. For partial references use
  `coc_reporting_bounds.outcomes` for the sharp paired flag range.
  For cloud MAE, assign all gaps first to clear then to cloud. The difference
  of the two absolute errors is monotone between those endpoints. With no
  confirmed visible area, MAE is conditional on some sky being visible.
  Show confirmed-visible and confirmed-low-obstruction subsets separately.
  A label bound is not a confidence interval.
* Report equal-block means as primary descriptive estimates, equal-frame
  sensitivity and leave-one-block-out results. Draw 10,000 paired resamples
  of whole groups including all ties, retaining both arms and all frames.
  Use the same draw for lower and upper endpoints, report their percentile
  intervals separately and show the number of groups driving each change.
  Historical groups merge adjacent dates and duplicates. Their bootstrap
  measures sensitivity of development estimates, with shared fitted folds.
  It cannot establish independent performance.
* For each numerical subset, bound the sample variance of group means using
  the sum of squared pairwise distances divided by G(G−1) for G groups.
  The minimum distance is zero for overlapping intervals. The maximum
  uses opposite endpoints. The resulting SD bounds can be conservative
  because different pairs may require incompatible choices of the same
  unknown labels. Use them to check planning assumptions on this roster,
  never as a known future variance.

### Fixed-horizon decisions and power

For a new, independent confirmation set, freeze the horizon and estimands
before unblinding. One random anchor per independent night or longer block
enters the primary binary test. Additional frames support numerical quality
and cluster-level diagnostics. The proposed conservative decision requires
**both** fewer bad reports **and** more good reports in one direction.
Otherwise report a trade-off or inconclusive evidence. This is a research
criterion, never an automatic production gate.

Use [exact conditional McNemar tests](https://pmc.ncbi.nlm.nih.gov/articles/PMC3716987/)
on discordant pairs, allocating 0.05 across two endpoints and two directions
(one-sided 0.0125 each). For each direction take the least favorable feasible
sign on every unresolved anchor for each endpoint. Ties affect rates but
do not supply discordant pairs. Require both tests to pass under these
worst cases. A comparison with no discordances is inconclusive. No optional
stopping, post-hoc exclusions or confidence claims about individual strata.

`power.json` contains 20,000 simulated trials per fixed scenario and horizon.
The hypothetical proportion of consequential outcome changes is 3% or 6%.
Half swap good and bad. A quarter change only bad and a quarter only good
through abstention. For total change probability q and equal favorable
difference d in each endpoint, assign favorable direction probability
(1 + d / (0.75 q)) / 2 within each category. An additional 0, 0.25 or
0.5 percent of all anchors are true ties with labels permitting an adverse
swap. Count them against the proposed winner. The probability of passing
both tests is joint power, with simulation standard error at most 0.36
percentage points. Compare the first tested horizon reaching 80%, without
claiming an exact minimum. Scenario parameters are assumptions, not fitted
event rates.

Numerical planning is separate. For paired absolute-error difference SD s,
target change d in percentage points, m usable exposures per independent
night and within-night correlation r, the normal approximation gives
`ceil(((1.960 + 0.842) s/d)^2 (1 + (m−1) r)/m)` nights. This assumes equal
cluster size, a two-sided 5% test and 80% power. It ignores missed pairs,
missing truth and small-sample corrections. Estimate those, dispersion,
dependence, obstruction prevalence, history yield and the fraction of
discordances that can be adjudicated in the pilot. Use a disjoint future
sample after fixing the confirmation design. Confirmatory numerical claims
would require their own prespecified error budget.

## Reproduce on node01

Use the repository root and the COC environment. Set `new_run_id` to a fresh
name. The commands reject changed inputs and existing output files.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
root=/scratch/achernar_ml_runs/achernar-coc-runs
run=$(python3 -m ml.run_storage coc "$new_run_id" --minimum-gib 2)
python -m ml.eval.coc_night_design \
  --database /scratch/achernar-ibr78/public/lenghu_sky8_bulk/pairs.sqlite3 \
  --legacy "$root/legacy-ibr78" --out "$run/design"
python -m ml.eval.coc_night_replay \
  --quorum "$root/ibr111-quorum-20261228T223928Z/result.json" \
  --predictions "$root/ibr104-registered/replay.json" \
  --out "$run/design/results.json"
python -m pytest -q ml/tests/test_coc_night_design.py
```

`schedule.json` contains the metadata draw, mask IDs and zero-based anchor
indices. `power.json` contains planning assumptions and curves. `results.json`
contains the development diagnostics and source digests. The independent
human reference and confirmation phases require new evidence.
