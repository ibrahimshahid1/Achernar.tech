# Coded entrance-pupil response for co-moving glow

The fallback independent-guide replay confirmed 13 of 16 exact motion aliases, including
when the modeled sky translation differed from the shell by ±0.25 px. A
different measurement is needed when positions agree. At large defocus,
portions of the entrance pupil map to structure within a stellar image. This
study models how that structure changes when complementary sectors of the
entrance pupil are blocked. The geometric-optics approximation and its
diffraction limits are described in
[Phasing segmented mirrors using defocused images at visible wavelengths](https://academic.oup.com/mnras/article/366/2/537/1215789).

## Acquisition and measurement

At one existing broad-pupil focus station, reuse the open upstream science
exposure and acquire four images through two hypothetical complementary
entrance masks in A, B, B, A order. Mask A transmits angular sectors 0, 1, 2,
5, 8 and 9 of a 12-sector pattern. Mask B transmits the other sectors. The
commanded focus and pointing are fixed throughout the sequence. Interpolate
the A images to the mean midpoint of the B images and subtract their average.
This cancels additive drift that is linear in time at each pixel. The fit
requires consistent gain and exposure duration, known mask states, bounded
timing, and registered detector coordinates.

The assay measures each polarity in central sector samples inside each
pupil, where mask edges and small coordinate errors contribute less. It
requires a common valid pixel footprint across all frames. It estimates
local sky from a surrounding collar and divides the signed response by the
measured signal in the open exposure. Three independently identified,
nonoverlapping reference stars calibrate the relative response in the same
frames. Both polarities need enough well-supported sectors, adequate signal,
and agreement with the reference amplitude. The orientation and handedness
of the projected mask pattern are calibrated inputs. The target cannot tune
either to maximize its own score.

The four added one-second exposures and assumed half-second readouts cost
at least six seconds, plus initial mask installation, two mask changes and
settling. Both masks transmit roughly half the entrance area. Acquisition
would require an indexed mask carrier, repeatable alignment, raw linear
frames, trustworthy reference stars in the field, stable detector gain and
image geometry, and enough signal after masking. The simulation uses a
geometric pupil with a central obstruction, vanes and asymmetric illumination,
convolved with seeing. It includes brightness variation, sky, drift, read
and source noise, quantization, exclusions and center/radius perturbations.
The phase model assumes field-specific errors within 0.045 rad. Real mask
transfer, diffraction, flexure, vignetting, registration, reference
availability and acquisition time remain unmeasured.

## Development results

Each of 48 fresh layouts supplies one already offered target per cohort.
The original open frame is identical across the matched stellar and
nonstellar cases. The source geometry offered to the assay is a synthetic
surrogate for a prior pupil measurement, with up to 1.45 px error per axis
and 3.5% in radius. The study measures the cue conditional on this upstream
proposal. Combined detection, guide and coded-aperture performance would
require a joint evaluation. Open-frame flux estimates and reference
responses come from the observed images. Only the renderer and scorer see
the injected properties and source labels.

| Cohort | Measured coded response |
| --- | ---: |
| Stellar pupil | 35/48 |
| Stellar pupil with a 13 px strip exclusion | 26/48 |
| Co-moving detector shell | 0/48 |
| Co-moving detector shell with strip exclusion | 0/48 |
| Detector shell with scalar A/B modulation | 0/48 |
| Optical ghost with code rotated 30° | 0/48 |
| Detector shell with a 25% optical ghost component | 0/48 |
| Optical ghost with code rotated 6° | 35/48 |
| Pixel-identical optical ghost | 35/48 |
| 82% optical component with either stellar or ghost label | 34/48 each |

For the 4.5–8, 12–27 and 42–100 ADU peak source strata, response rates were
3/16, 16/16 and 16/16 for stars. The strip gave 0/16, 13/16 and 13/16. Adding
42 ADU of localized noise per coded frame reduced those counts to 0/16,
0/16 and 3/16. Clipping, missing sector coverage, missing exposures,
missing references, invalid state or timing, changed gain, a 30° alignment
error and one 15 px frame registration error each yielded 0/48 responses.

An all-optical ghost and the matching star share their pixels, exclusions,
timestamps and calibration. A corresponding matched blend shares 82%
optical response between opposite labels. The study verifies identical
outputs across both paired nulls. A positive measures a compatible pupil
response under the stated model. During use as a stellar-admission proxy,
those same responses would admit 35/48 exact ghosts and 34/48 blended
ghosts. The estimator leaves stellar identity undetermined in every case.

## Reproduce

Allocate a fresh node01 SSD run as described in [ML experiment storage](../../README.md#experiment-storage).
Run from the captured source tree in the pinned BGE Python environment.

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m ml.eval.bge.glow_identity_study "$run/development" --stage development
python -m unittest -v ml.tests.test_bge_glow_identity
```

The reference run is
`/scratch/achernar_ml_runs/achernar-bge-runs/ibr80-identity-20261228T215730Z`.
The `development` output contains the protocol with source digests and seeds,
1,008 case records with inputs and decisions, and the cohort summaries. The
six-layout exploratory design run has its separate source snapshot.
