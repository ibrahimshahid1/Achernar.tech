# Learning from partially labeled camera footprints

The public survey often leaves the 30% obstruction decision unresolved.
Assign all unmarked pixels to visible sky to obtain the lower obstruction
bound and to obstruction to obtain the upper bound. Two images with
disjoint intervals have a provable order even if one cutoff is unknown.

## Pairwise ranking

Compare integer pixel counts by cross multiplication. Discard equality,
overlapping intervals, missing geometry and pairs within the same episode.
Give each represented unordered episode pair the same total weight. Fit a
pairwise logistic loss with standardized predictors, no intercept and a
0.05 ridge penalty. A control uses only definite high versus definite low
comparisons. Neither fit uses agent drawings.

The registered-history experiment supplies five episode folds, three seeds
and upstream predictions for each single and double exclusion. Training
examples use predictions that exclude their own episode and the assessment
fold. The ranker fits within the outer training set. Its nominal cutoff
uses the top 10% of its own training scores for each route. Ties at the
cutoff remain unflagged. The 5%, 15% and 20% tails measure sensitivity.
Only a verified predecessor enables the paired model. All other exposures
use current appearance alone.

The 645 development images generate 1,935 calls. Each row below omits
three mandatory warnings for one missing footprint. High and low count
warnings on calls whose original labels prove the outcome.

| Rule | High / 75 | Low / 402 | Ambiguous / 1,455 |
| --- | ---: | ---: | ---: |
| Archived RGB risk score | 25 | 24 | 193 |
| Archived registered persistence | 44 | 5 | 147 |
| Definite pairs, separate training tails | 19 | 5 | 109 |
| All provable orders, separate training tails | 14 | 5 | 105 |
| All orders, matched by fold and seed | 31 | 7 | 158 |
| All orders, also matched on history availability | 42 | 6 | 148 |
| All orders, transfer training counts per route | 41 | 6 | 145 |
| Definite pairs, transfer training counts | 44 | 4 | 150 |

The allocation to paired images explains much of the difference. The
matched rows use assessment ranks and are retrospective. Matching within
history groups uses raw scores to avoid percentile ties. The difference
in high warning rates shrinks from −40.0 to −2.67 percentage points,
with a 95% episode bootstrap range of −11.90 to +6.41 for the latter.
Just 18 episodes supply definite high images. The three calls on each
image share labels. Transferring the archived training counts is a
post-hoc check that uses training scores only.

## Effect on numerical cloud reports

Keep RGB risk, history availability, repeat and margin checks. Count a
bad report when obstruction exceeds 30% or absolute cloud error exceeds
25 percentage points. Compute changes jointly over all possible camera
completions, requiring every prediction for an image to share one truth.

| Persistence rule | Reports | Images | Certain errors | Change in bad reports |
| --- | ---: | ---: | ---: | ---: |
| Archived | 653 | 303 | 10 | 0 |
| Replace with interval order | 691 | 321 | 14 | +4 to +38 |
| Replace and transfer training counts | 666 | 311 | 13 | +2 to +14 |
| Replace with definite pairs and transfer counts | 653 | 303 | 10 | 0 |
| Add interval order veto with transferred counts | 652 | 303 | 10 | −1 to 0 |

The original combined checks suppress every definite high call. They
leave 458 of 653 reports unresolved. Keep this development comparison
and withhold deployment.

## Whole-image glare and spatial detail

After inspecting misses we tried current brightness, color, clipping,
contrast at the brightest region and fine detail at two scales. Each of
five outer folds uses four double-excluded fits for its cutoff. Use the
[patch audit](coc_local_obstruction.md) roster, count each image once
and spend the same 64 warnings, plus the mandatory geometry warning.

| Retrospective ranking | High / 25 | Low / 134 | Ambiguous / 485 |
| --- | ---: | ---: | ---: |
| Registered persistence | 16 | 0 | 48 |
| Whole camera, native 512 | 3 | 6 | 55 |
| Whole camera, 128 grid | 5 | 7 | 52 |
| Native detail alone | 8 | 7 | 49 |
| Photometry alone | 1 | 4 | 59 |

The native score missed all six definite high images without verified
history. Adding it as a veto only on that route at the training cutoff
flags another 14 ambiguous images and one low. Only one of 25 definite
high images came from the newer camera geometry. Transfer to another
optical train remains untested.

## Replay on node01

Use the COC environment with SciPy available for spatial filters. The
order replay uses recorded prediction tables and verifies the registered
digests, outer scores, episode assignments and area evidence. The glare
study reads public development frames. Both are offline analyses.

```sh
base=/scratch/achernar_ml_runs/achernar-coc-runs
public=/scratch/achernar-ibr78/public
run=$(python3 -m ml.run_storage coc ibr111-order-$(date -u +%Y%m%dT%H%M%SZ))
python -m ml.eval.coc_obstruction_order_study \
  --runs "$base/legacy-ibr78/ibr99" \
  --screen-path "$base/ibr104-registered/texture.json" \
  --replay-path "$base/ibr104-registered/replay.json" --out "$run/order.json"
python -m ml.eval.coc_scatter --human "$public/ibr97-development" \
  --manifest "$base/legacy-ibr78/ibr94-source/manifest.json" \
  --database "$public/lenghu_sky8_bulk/pairs.sqlite3" \
  --baseline "$base/ibr111-local-obstruction-20261228T220704Z/final/rows.json" \
  --output "$run/scatter.json"
```
