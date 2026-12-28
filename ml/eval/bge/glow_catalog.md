# Independent sharp catalog for broad-pupil recovery

A sharp exposure supplies an independent set of compact centroids. Two separately noisy broad science exposures supply pupil candidates, a width change and masked-recovery proposals through the existing development pipeline. The experiment uses an ordinary optical train with a detector invalid-pixel strip. It requires no new optical mask. For a real session, preserve linear data, the camera mode and detector coordinates as specified in the [per-rig focus calibration workflow](../../../tools/focuser-calibration.md).

The position check fits a bounded similarity transform for each science epoch from other detected stars. The candidate and nearby detections are excluded before fitting. Coarse pointing supplies candidate anchor links. The residual and candidate-position checks use held-out links. A target is eligible only inside the anchor footprint and must support one unambiguous compact source. A recovered target can have a missing first-epoch measurement caused by the detector strip. The second stage reduces the existing 2 px allowance to the larger of 0.50 px and twice the largest held-out residual, with a 2 px cap. The residual scale is an experimental engineering allowance. It has no calibrated confidence interpretation.

The coarse pointing prior comes from the simulated shift with a bounded error.
The link search allows the full translation, scale and rotation envelope.
The footprint uses the fitted science-frame locations of the anchors.
Collinear anchors fail the check. A usable candidate must lie more than
1.05 px inside each edge of their convex hull. These assumptions need an
independent check on a measured field.

## Reproduce

Each experiment writes its protocol and source hashes before measurement, then writes per-layout `rows.jsonl` and `summary.json`. Each layout shares images and noise draws across its paired variations. Count layouts as the independent units. The first experiment tests 16 layouts across 12 variations. The residual follow-up uses 16 distinct layouts, random offset direction per layout and known offsets from 0 to 3 px. Real targets also receive independent per-epoch position jitter. The 0.25 px jitter disk and 0.75 px stress displacement are synthetic conditions.

```sh
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run=$(python3 -m ml.run_storage bge ibr80-glow-catalog-$(date -u +%Y%m%dT%H%M%SZ))
python -B -m ml.eval.bge.glow_catalog_study "$run/catalog"
python -B -m ml.eval.bge.glow_catalog_residual "$run/residual"
```

Use the node01 BGE Python environment. The fitted-footprint results below
are in `/scratch/achernar_ml_runs/achernar-bge-runs/ibr80-catalog-geometry-20261228T222525Z/fitted/first/{catalog,residual}`.
The parent directory contains the source snapshot and replay script. The
earlier runs used the pointing prior for the footprint and consequently
retained three extra peer votes in the residual experiment.

## Position-only catalog results

| Target condition | Accepted by guide | Accepted by guide and catalog |
| --- | ---: | ---: |
| Stellar, recovered from first-frame strip | 16/16 | 16/16 |
| Stellar, no strip | 16/16 | 16/16 |
| Co-moving glow, absent compact counterpart | 16/16 | 0/16 |
| Co-moving glow, far spurious compact entry | 16/16 | 0/16 |
| Co-moving glow, near spurious compact entry | 16/16 | 16/16 |
| Exact coincidence null | 16/16 | 16/16 |
| Offset-moving field | 0/16 | 0/16 |

All nominal retained targets had HFR error within 10%. The catalog declined all 16 real targets in each of five challenge cases with a faint reference target, a compact blend, too few anchors, held-out anchor disagreement, or rotation outside the model. In nominal masked fields the catalog kept 65 of 173 guide-accepted paired votes, plus all 16 new masked target recoveries. It kept 81 of 189 paired votes in nominal unmasked fields. All 108 losses in each paired-vote comparison were outside the anchor footprint. This coverage cost matters if the catalog is applied to routine peer votes.

The nominal masked target distance to the compact match ranged from 0.024 to 0.167 px. The largest held-out-anchor residual ranged from 0.088 to 0.405 px. The near-spurious compact entry left target residuals of 0.861 to 1.113 px. The follow-up tests the smaller uncertainty-scaled allowance on new measurements.

## Residual follow-up

The prior guide witness accepted 16 of 16 masked target proposals at every offset. The compact match and residual check retained 16 of 16 nominal real targets, all within 10% HFR error. At 0.75 px stellar jitter, it retained 2 of 16 and declined the other 14. The nominal layouts retained 51 of 166 guide-accepted peer votes after the footprint requirement. All 51 survived the residual check.

| Spurious compact offset (px) | Guide and catalog false accepts | With residual check |
| ---: | ---: | ---: |
| 0, exact coincidence | 16 | 16 |
| 0.15 | 16 | 16 |
| 0.30 | 16 | 13 |
| 0.50 | 16 | 7 |
| 0.75 | 16 | 2 |
| 1.00, 1.25 and 1.50 | 16 each | 0 each |
| 2.00 | 5 | 0 |
| 2.50 and 3.00 | 0 each | 0 each |

The exact-coincidence scene shared all observed pixels and all proposal decisions with its real stellar pair. A genuinely coincident stellar image or compact artifact remains indistinguishable with this observable. The measured retention and false admissions describe these simulated layouts. Real camera sampling, repeatability of sharp-reference registration and capture overhead remain unmeasured. The experiment admits only candidate positions, so width quality remains a separate check.
