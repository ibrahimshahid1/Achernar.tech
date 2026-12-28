# Background-estimation benchmark (`ml/eval/bge`)

Seeded simulations with known truth, a Python SEP 1.4.1 reference, the Rust
daemon through its `bge_eval_bridge` test, and one command that scores them
(audit BGE-09, BGE-14, BGE-22, part of BGE-23).

## The command

From the repository root, with the Python environment that has the pinned
`ml/requirements-public-data.lock.txt` (numpy 2.5.4, sep 1.4.1; Python >= 3.12):

```sh
python -m ml.eval.bge.run_benchmark --out <dir> [--rust --repo <checkout with achernar-daemon>] \
    [--cargo-target-dir <dir>] [--mesh-study] [--timing] [--save-maps]
```

- Without `--rust` every Rust row is `skipped: --rust not requested`.
- `--rust` runs `cargo test --release bge_eval_bridge -- --ignored --nocapture`
  with `ACHERNAR_BGE_EVAL_MANIFEST`/`ACHERNAR_BGE_EVAL_OUT`. A missing test or a
  failed build (no test binary ran) is reported as `skipped: rust bridge
  unavailable (...)`, never as a pass. A test that compiled and then failed
  (panic, "test failed", a signal) is `failed` with the reason. A revision
  whose SEP backend is not built is reported as
  `skipped: rust sep backend not integrated at <rev>`.
- `--mesh-study` adds the SEP mesh-size / source-footprint study; `--timing`
  adds 6000x4000 host timing and peak memory.
- `--split dev` (default) runs the development set: the 22 pre-existing
  scenarios, the 3 pre-existing sweeps and the BGE v2 development variants
  (`dev_*`). `--split holdout` adds the held-out sets (`ho_*`) and refuses to
  start (exit 2, before any held-out frame is rendered) unless
  `ml/eval/bge/acceptance/synthetic-v2.json` is tracked in git
  (`git ls-files --error-unmatch`) and unchanged versus HEAD
  (`git diff --quiet HEAD --`); results record that file's last commit and
  sha256 under `acceptance_criteria`. The held-out run includes the
  development set so one `results.json` serves every criterion;
  `--holdout-only` drops it.
- `--methods` takes method ids or groups: `default` (the five pre-v2 rows;
  the default for `dev`), `matrix` (every row of the BGE v2 matrix below; the
  default for `holdout`), `python`, `python_variants`, `rust`,
  `rust_variants`.
- `python -m ml.eval.bge.acceptance.evaluate --results <results.json> [...]`
  applies the predeclared criteria of `acceptance/synthetic-v2.json` (read
  only) and prints `pass` / `fail` / `not_evaluable` per criterion and
  implementation (`--out` writes JSON). Several results files are merged; the
  interpretations it fixes are listed in its module docstring.

Outputs in `<dir>`: `results.json` (schema `bge-eval-results-v1`; every
scenario x method has `status` in completed | unsupported | skipped | failed
with a `reason`), `summary.md`, `configs/` (effective configurations and
sha256), `input_hashes.json`, `bridge_inputs/` (manifest + raw pixels/masks),
`bridge_outputs/`, `catalogs/`, optional `maps/`, `mesh_study/`, `timing/`, `logs/`.

**Statuses.** A row has four stages: background, noise, detection, hfr
(width measured on at least one accepted star; `not_applicable` when the
scenario has no stars). `completed` = every applicable stage ran and is
scored. `unsupported` = at least one stage could not measure; if other stages
completed, the row is `partial` (`results.json`: `partial: true`,
`scored_stages`, `unscored_stages`, and `scored` per stage; `summary.md`:
`partial: <reason>`). Its numbers cover only the scored stages and must not be
aggregated with completed rows. `skipped` and `failed` rows carry no numbers.
A focus sweep is `completed` only when the fit succeeded and every frame has
an HFR; `partial` when the fit succeeded over a subset (frame counts given);
`failed` otherwise.

Tests: `python -m pytest -q ml/tests/test_bge_fixtures.py`. Tests that run SEP
ERROR with "missing prerequisite: sep==1.4.1" when the pinned wheel is
absent; the others (truth, metrics, bridge, statuses) run without it. The
benchmark command itself requires SEP.

## Experimental mesh policies (development only)

Compare the production noise policy with opt-in experiments using the
same dip/annulus and deblend-regrouping gates. Run from the repository root.

```sh
python -m ml.eval.bge.run_benchmark --out <dir> --rust --split dev \
    --scenarios dev_z114_mesh_support dev_z114_ridge dev_amp_glow_ridge \
    --methods python_sep__n2g2 rust_sep__n2g2 mesh_support_candidate ridge_candidate continuum_candidate shape_candidate curvature_candidate gap_candidate compact_candidate profile_candidate recheck_candidate
```

- `mesh_support_candidate` (`n21g2`) restores detector-only support in tiles
  that would lose SEP's 50% coverage after source masking.
- `ridge_candidate` (`n22g2`) adds a scale choice before both SEP passes.
  Each fully contained, at least half-supported tile contributes a median and
  an interquartile range (IQR). A row or column votes when its highest median
  rises above the lowest median on **each** side by at least eight times the
  lower quartile of tile IQRs. A strict majority of rows or columns, at least
  three votes, triggers refinement. Both axes must have at least three full
  tiles and the reference IQR must be positive.
- Refinement divides both tile dimensions by four (integer division) only
  when each resulting dimension is at least 16 px. The standard 3×3 median
  filter widens to 5×5 on this grid to reduce subtraction of broad pupils.
  Custom filter dimensions stay unchanged. The hashed config records this
  rule and `refinement.effective_mesh_px` records the actual grid spacing.
  Detection uses the reported background and RMS, with no object filtering
  before the raw catalog is recorded.

- `continuum_candidate` (`n23g2`) also tests for a smooth residual ridge.
  It estimates pixel noise from the median absolute mixed difference over
  usable 2×2 samples. Sharp fourth differences on 4 px block means protect
  stellar edges. A strict majority of rows or columns (at least three) must
  contain both a rise and a later fall exceeding four pixel-noise sigmas on
  a 16 px grid. Detector gaps break these profiles. In at least three disjoint
  48 px patches, gradient tensor coherence must exceed 0.9 and one eighth
  of the 4 px blocks must show unprotected gradients above one sigma. This
  checks for aligned flanks, which helps preserve smooth, broad stellar wings.
  Either the coarse ridge test or this new test can select the finer grid.
  Only the new test enables a bilinear correction to the final SEP background
  map. The correction tapers near sharp edges and masks and ramps up from
  two to four sigmas of residual. It leaves the SEP RMS and scalar estimates
  unchanged on that grid. `refinement.continuum_pixels` counts actual changes
  to stored background levels outside the detector mask. Very narrow ridges
  can still trigger the edge protection and break up into false sources.

- `shape_candidate` (`n23g4`) uses the same correction and raw catalog.
  When the correction changes at least one background pixel, it also checks
  the SEP footprint ellipse of each single, unblended source against the
  existing focus ellipticity limit (1 − b/a ≤ 0.35). A short ridge fragment
  may look round in the larger crop. Regrouped families retain the original
  crop and blend tests. This additional check shares the `elongated` tally
  and preserves the original candidate order and examination budget.

- `curvature_candidate` (`n24g4`) keeps the `n23g4` focus gates. For thin
  ridges that resemble stellar edges, it tests alignment of the Laplacian
  gradient over 13×13 blocks. The gradient RMS must exceed twice the estimated
  pixel noise, the central 3×3 energy density must be at least half that of
  the full window, and tensor coherence must reach 0.8. Aligned windows must
  reach at least a quarter of rows or columns. This permits the ridge to
  continue across short gaps in alignment at junctions. The original flank
  and gradient tests still apply. Within six blocks of the aligned windows
  a separable five-sample quadratic fit replaces bilinear residual interpolation.
  Its weight falls to two thirds and one third over the next two blocks.
  The fit skips stencils touching excluded pixels. Elsewhere the block
  correction remains in effect. Compact sources close to a ridge are still
  at risk of oversubtraction. Inspect genuine matches and HFR bias alongside
  changes in fragment counts.

- `gap_candidate` (`n25g4`) keeps the curvature activation, noise estimate
  and focus criteria. Near a selected ridge, an excluded pixel can supply
  a **temporary stencil estimate** if observed samples bracket at most 12
  missing positions along a row, column or diagonal. Each chord uses cubic
  Hermite interpolation with one-sided slopes, or linear interpolation
  without both outer samples. Chord weights scale as inverse length to the
  sixth power. Only gaps within six blocks of positive curvature weight
  qualify. These estimates support the correction and its edge taper only.
  They never serve as interpolation anchors, vote for ridge alignment, enter
  SEP or make a detector pixel usable. Wider gaps can still leave residual
  detections. Compare with `n24g4` on masked and unmasked pairs.

- `compact_candidate` (`n26g4`) uses the same ridge selection and gap
  repair as `n25g4`. Before fitting the residual, it checks for compact
  peaks with a five-point fourth difference at two-pixel spacing on
  **both** axes. Each response must exceed five times its expected noise
  (√70 times the empirical pixel sigma). At a local maximum of the summed
  responses within two pixels, it estimates sky through a four-pixel-radius
  disk using the same short chords, with all peak disks and detector
  exclusions removed from the anchors. Insufficient brackets leave the
  `n25g4` stencil intact. These estimates change only the fitted sky.
  Peak disks do not extend the detector mask or change the original edge
  taper, SEP input, RMS checks, raw extraction criteria or focus gates.
  A sharp junction or bright pupil rim can still resemble a compact peak.
  Compare shared-star HFR errors separately from newly recovered stars.

- `profile_candidate` (`n27g4`) starts from `n26g4`. Simple disk
  interpolation can absorb stellar wings and bias HFR downward. For
  isolated compact peaks this variant estimates the stellar contribution
  to the sky stencil using 63 circular Moffat profiles with β = 3.5.
  Widths range from 2 to 5 px FWHM in 0.5 px steps. Each axis has
  subpixel offsets of −0.5, 0 or 0.5 px. The fit compares the sum of
  horizontal and vertical fourth differences, which cancels locally
  cubic sky structure. The strongest positive projection supplies the
  least squares amplitude. Correction requires a normalized projection
  of at least 0.5, full detector support in a 19×19 window and no other
  peak whose window would overlap. Otherwise the `n26g4` interpolation
  remains. Only the temporary sky stencil has the fitted flux removed.
  Detection and HFR still use the original image and the measured sky.
  Compare HFR bias by brightness, shape and distance from the ridge.
  Strongly elongated or defocused sources can fall outside this model.

- `recheck_candidate` (`n28g4`) keeps the original ridge selection and
  strong peak fits. It tests additional sky-model proposals with a
  fourth difference above three noise sigmas on each axis. A weak proposal
  must have a normalized projection **above 0.65**, complete detector
  support and a fitting window disjoint from all strong peaks and all other
  qualifying weak peaks. This affects the temporary sky model only.
  Extraction and focus thresholds are unchanged.

  To recover ridge continuity through a bright star, this variant repeats
  the curvature test on observed blocks after subtracting fitted strong
  profiles. Weak peaks, disk interpolation and repaired detector gaps cannot
  vote. Continuation weights can only increase within six blocks of the
  original positive weights. The edge taper uses the evidence collected
  before any compact-source correction. As with the previous variants,
  inspect individual HFR errors and measure false detections separately
  on empty and populated frames.

These groups are excluded from `default` and `matrix` and refused for
`--split holdout`. Inspect on-source fragments, unmatched focus stars and
HFR bias alongside off-source detections. A broad stellar profile can still
contaminate fine meshes or be detected as multiple arcs.

For these experimental mesh policies, the Python reference preserves the
exact zero scatter of an observed 1×1 bottom-right mesh in each SEP pass.
The symmetric median filter at this corner contains only that node. Rounding
during spline inversion can otherwise hide the zero and permit detection
where Rust reports `zero_empirical_scatter`. SEP interpolates an excluded
singleton, so this rule applies only to an observed sample.

Use `--scenarios dev_z114_masked_crossing` to isolate compact-source loss
from mask handling. Eight skies each have a clean copy, an excluded
rectangle at the junction and a diagonal detector defect. Each copy has
the same noise with and without ten Moffat stars. Each star's truth includes
`ridge_offset_px` (0, 6, 16, 32 or 56) and `injected_flux_adu` (1,800 or
7,200). For a paired flux check, subtract the estimated background change
between the stellar and empty frames from the known source image, then
project the residual onto the original source in a centered 17×17 window.
Report this fraction separately from focus matches and half-flux radius.
The 24 pairs represent eight distinct sky and noise realizations.

Use `--scenarios dev_z114_thin_ridge` for 40 additional development pairs.
The primary 1/e half-width is 5–10 or 10–16 px. Half the pairs include a
second ridge, and half in each group bend sinusoidally. The 12 stars in
each stellar frame have a common pupil radius of 8, 13, 19, 25 or 32 px.
Each pair shares a noise draw. In particular, count false detections even
when no usable focus measurement survives.

For a wider stress test, use `--scenarios dev_z114_ridge_stress` with the
same methods. The 48 pairs share their noise and sky within each pair. The
primary Gaussian ridge has a 1/e half-width of 18–35 or 45–79 px. Half of
the scenes add a crossing ridge. Each populated field contains 12 pupils
with outer radius 6, 12, 18 or 26 px. Compare raw false detections and
false focus accepts on empty frames separately from matches, fragments
and unmatched focus accepts on stellar frames. Retain frames where
detection ran but no usable star provided an HFR.

## Three comparisons, three interpretations

1. **Simulated truth** — correctness under controlled assumptions; not
   real-camera accuracy. Sensitive to how well the simulation matches real
   sensors and skies.
2. **Cross-implementation agreement** (Python SEP vs Rust SEP on identical
   input bytes and configuration) — implementation consistency, not physical
   validation. Reported against the predeclared D-006 bounds as diagnostics:
   B maps, raw R maps (compared whatever the noise status, e.g. the negative
   spline of `steep_ridge_background`), globalback, globalrms (only when the
   daemon reports a measured rms) and catalogs, for the benchmark frames and
   every mesh-study run. Segmentation maps are not compared (the bridge does
   not export them).
3. **Real frames** — not run. `real_frames.py` loads a real-frame manifest for
   a future run, emits observations only, refuses accuracy or pass/fail
   without a predeclared thresholds file, and never opens hold-out frames
   unless explicitly requested with such a file.

## Methods

| id | kind | what it is |
| --- | --- | --- |
| `python_sep` | reference | `sep.Background` (bw=bh=64, fw=fh=3, fthresh=0) with mask = invalid, bad_pixel, edge, native_saturation, non-finite (non-finite pixels also set to 0); `sep.extract` on `I - B(x,y)` with masked pixels 0 and the same mask passed (as the daemon adapter does), `err = R(x,y)`, thresh 5, minarea 5, 3x3 `[[1,2,1],[2,4,2],[1,2,1]]` kernel, `filter_type="conv"`, deblend 32 / 0.005, clean 1.0, pixstack 300000. Config hashes equal the daemon defaults (`80eab0fb...`, `4f4499cd...`). |
| `python_global_scalar` | comparator | One iteratively 3-sigma-clipped median and std over usable pixels, used as constant B and R. Not the Rust legacy method. |
| `oracle_true_background` | oracle | The truth B and sky noise R fed to the same detection/HFR path. Separates background error from detector/estimator effects. Not a method. |
| `rust_legacy_global_clip` | Rust | Daemon legacy path through the bridge; alias of `rust_legacy__g1` (peak_count_v1 sent explicitly). |
| `rust_sep` | Rust | Daemon opt-in SEP path through the bridge; alias of `rust_sep__n1g1` (frame_wide_v1, peak_count_v1, no regrouping sent explicitly). |

### BGE v2 method matrix (`docs/bge-v2-spec.md` §4)

`n1` = noise policy `frame_wide_v1` (D-018), `n2` = `masked_local_v2`;
`g1` = blend gate `peak_count_v1` without SEP deblend regrouping, `g2` =
`dip_annulus_v2` with regrouping.

| id | what it is |
| --- | --- |
| `python_sep__n1g1`, `__n2g1`, `__n1g2`, `__n2g2` | The Python reference of the daemon's SEP path: the labeller's `psf_measure.estimate_spatial_background` (noise policy), `sep.extract` with the daemon settings plus segmentation map, then the labeller's Rust-parity focus gates `psf_measure.focus_quality` (a port of quality.rs `measure_stars`: 48 examined / 16 used, saturation, edge, deblending policy or regrouped family, crop masked/saturated/`invalid_noise_support`, aperture SNR, core pixels, ellipticity, gate 5, HFR by the daemon's curve of growth). |
| `rust_legacy__g1`, `rust_legacy__g2` | Daemon legacy path through the bridge with the stated gate. |
| `rust_sep__n1g1`, `__n2g1`, `__n1g2`, `__n2g2` | Daemon SEP path through the bridge. |

Rust variants are sent to the bridge as method-id backends (one bridge run;
each id forces its backend, noise policy, blend test and regrouping); the
plain `legacy_global_clip` / `sep` strings would run the daemon's current
defaults (now v2) and are never used to label a row. `python_sep` keeps its
harness acceptance policy (`ACCEPTANCE_POLICY`) for continuity: its blend
rule rejects any star with another catalog centroid inside its HFR aperture
(a "neighbour" rule), not the daemon's gate 5, so `python_sep` and the
`python_sep__*` rows are not interchangeable. Rows of every SEP variant
record `refinement` (spec §3.7), `gate_diagnostics` (`annulus_exempt`,
`regrouped_accepted`, counted over accepted stars), `star_gates_config_sha256`
and `accepted_stars` (x, y, hfr).

All three Python rows share one detection, acceptance and HFR path
(`ACCEPTANCE_POLICY` in `python_methods.py`, an evaluation-harness policy
modelled on the daemon's gates, not the daemon's policy): reject SEP-truncated
or border-touching objects, deblended children, any masked/non-finite pixel
within the HFR aperture (native saturation tallied separately), aperture SNR
< 5, ellipticity 1 - b/a > 0.35, a neighbour centroid inside the aperture.
HFR = `sep.flux_radius(frac=0.5, subpix=5)` on `I - B`, two passes:
`rmax1 = 20`, `rmax2 = clip(4*hfr1, 6, 63)` px.

SEP fabricates numbers in some cases; the Python reference detects them and
reports instead of scoring: no mesh with >= 50% usable pixels (SEP returns
back 0, rms 1 without error) -> `insufficient_support`; frame below
`min_meshes_per_axis * bw` -> `frame_smaller_than_mesh_grid`; any usable
`R == 0` -> `zero_empirical_scatter`; any usable `R < 0`, non-finite, or (D-018)
below 0.5 x the smallest positive filtered mesh sigma (SEP's bicubic RMS spline
undershooting, possibly while still positive) -> `invalid_rms_map`. These
rules come from `ml.labels.psf_measure.rms_map_validity`, shared with the
labeler and matching the daemon; its diagnostics are recorded under
`background_result.diagnostics.rms_map_validity`. Unresolved noise means
detection does not run.

## Scenarios (`scenarios.py`, generator `bge-fixtures-v1`)

Frames are 512x384 float32 ADU unless stated. Each generator uses
`numpy.random.default_rng` child streams of `SeedSequence(seed)`; seeds and
parameters are recorded in `results.json`. Parameters were chosen for physical
plausibility, not tuned to any method.

| id | content |
| --- | --- |
| `uniform_gaussian_sky` | 1000 ADU, sigma 10, no sources |
| `poisson_read_low_counts` | pedestal 100 ADU + 4 e-/px, Poisson + 1.8 e- read noise, gain 1; 25 faint stars |
| `quantization_coarse` | 200.3 ADU, analog sigma 0.5 rounded to 1 ADU |
| `quantization_plateau` | 200.2 ADU, analog sigma 0.05 -> exactly 200 off-source (zero scatter) |
| `gradient_linear_xy` | 0.4 / 0.25 ADU/px gradient |
| `vignetting_radial` | 1000(1 - 0.25 rho^2 - 0.05 rho^4) |
| `curved_bowl` | stress: 1000 + 0.02 r^2 |
| `steep_ridge_background` | 512x512, 1000 + 800 exp(-((x-256)/60)^2), sigma 5 (negative-RMS-spline reproduction) |
| `steep_ridge_amp600` | as above with a 600 ADU ridge: the RMS spline undershoots while staying positive (D-018; expects `invalid_rms_map`) |
| `amp_glow_corner` | +600 e- exponential corner glow, Poisson + read noise |
| `heteroscedastic_noise` | R(x,y) = 6 + 12 x/(W-1) + 4 sin(pi y/(H-1)) |
| `sparse_gaussian_stars`, `moffat_stars` | 40 isolated stars (Gaussian sigma 2; Moffat FWHM 5, beta 3) |
| `defocused_donut_stars` | annulus r_out 14, r_in 5, 1.2 px seeing |
| `crowded_field` | 300 Moffat stars + 20 close doubles (3-8 px); blend groups link at 8 px |
| `extended_emission` | exponential-disk galaxy + broad nebula, declared as sources |
| `native_clipping` | 14-bit clipping at 16383, clipped pixels in `native_saturation` |
| `bad_pixels_invalid` | hot/dead clusters and columns (`bad_pixel`), NaN/Inf (`invalid`), 4 px border (`edge`) |
| `tiny_frame` | 100x80 (below two 64 px meshes per axis) |
| `all_masked`, `all_nonfinite`, `zero_size` | no usable pixels / no finite pixel / 0x0 (zero_size is Python-only) |
| `sweep_moffat_fixed` | 13 positions 4000..5200 step 100, true p0 = 4630; Moffat FWHM sqrt(3.2^2 + (0.040 (p-p0))^2); gradient sky constant over the sweep; 24 bright stars |
| `sweep_moffat_changing_set` | as above plus 40 faint stars that drop out of detection away from focus |
| `sweep_donut` | annulus r_out = 0.028 |p-p0|, r_in = 0.35 r_out, 1.3 px seeing |
| mesh study | one 20-star jittered grid (flux 3e5) on the vignetting sky, footprints Moffat FWHM 3 / 8, donuts r_out 12 / 24 / 40; SEP bw = bh in {16, 32, 64, 128} |
| `timing_6000x4000` | 2000 Gaussian stars, gradient sky; timing only |

### BGE v2 sets (`dev_*` development, `ho_*` held-out)

Seeds: development 8101-8108, held-out 9101-9108, disjoint from every
pre-existing seed (101-122, 201-203, 301, 401; checked by the tests). Frames
of each set are `<set>_fNN` (sweeps `<sweep>_p<position>`); each frame draws
from `SeedSequence([seed, frame])`. Donuts are geometric-defocus pupil
shadows (`render_pupil_shadow`): a disk of radius r_out minus the obstruction
disk minus radial vane strips of width `w_img = (vane width / D) * 2 r_out`,
midpoint super-sampled with exact 1-D anti-aliasing of the strips, then
convolved with Gaussian seeing; their truth HFR is taken about the stamp's
flux centroid. Frames whose acceptance is a criterion hold at most 16
acceptable sources (the daemon's used-star cap), so the cap never decides a
truth source's fate. A source is `isolated` when every other source k
satisfies d > 2 L_j + L_k (L = r_out + 3 sigma for donuts, 1.5 FWHM Moffat).

| id | content |
| --- | --- |
| `*_newtonian_spider_donuts` | Z114-like: per frame one r_out (stratified over 6-32 px), obstruction 0.25-0.35, 4 vanes (3-vane variant on 2 of 8 frames; dev 1 of 4) of 0.5-1.5% D at one angle, seeing sigma 1.0-1.8 px; flux 5e4-1e6; 800x600 |
| `*_refractor_disks` | unobstructed disks, r_out 6-24 px |
| `*_comatic_donuts` | obstruction 0.25-0.35, brightness 1 + 0.4 cos(phi - phi0), obstruction offset <= 0.2 r_out, r_out 6-32 px |
| `*_close_doubles` | Moffat beta 3, FWHM 3-6 px per frame; 10 pairs (separation 3-10 px, flux ratio 0.2-1.0, primary 2e4-3e5) + 4 singles per frame; 640x480 (6 frames held-out, 3 dev) |
| `*_sweep_newtonian` | 13 positions 4000..5200 step 100, r_out = 0.03 abs(p - p0), obstruction 0.3, 4 vanes of 1% D, seeing 1.4 px, 20 bright stars, gradient sky (p0 4585 held-out, 4615 dev) |
| `ho_sweep_defocused_wings` | `sweep_moffat_fixed`'s generator (D-020 class) with seed 9106 and p0 4655 |
| `*_amp_glow_ridge` | Gaussian sky ridges +150..900 ADU (45-75 px, vertical or horizontal) on 1000 ADU, sigma 5; each amplitude once starless and once with 30 Moffat stars |
| `*_dense_defocused_field` | 80 spider donuts r_out 8-16 px per 640x480 frame, overlaps allowed |

**Truth.** `background` is B(x,y) (including pedestal); `noise_std` is the
expected std of the analog noise process (sources included), `noise_std_sky`
the same without source photons (what an RMS map estimates). In digitized
(quantized) scenarios the primary noise truth is the effective std of the
digitized values, computed exactly for `step*round(X/step)` with
`X ~ N(B, sigma)` (`digitized_moments`); the analog sigma is kept as a
labelled secondary truth (`R err analog`). Where the expected digitized level
differs from the analog level by more than 0.01 step (`quantization_plateau`),
the level is quantization-limited: bias is scored against the expected
digitized level and the analog bias is shown as secondary. An effective noise
below 0.01 step is not scoreable, and the oracle then reports the noise as
unresolved. Source footprints and the bright-star cut use the analog sigma in
digitized scenarios. Sources are
pixel-integrated (Gaussian exactly via erf; Moffat/annulus by midpoint
super-sampling). `hfr_true_px` is computed from the isolated noiseless stamp:
the radius enclosing half of the stamp flux inside the render radius
(`hfr_aperture_px`; Gaussian 6 sigma, Moffat 99.9% of model flux), with each
pixel's flux uniform over the pixel and exact circle-pixel overlap areas.
Validation (tests): for a Gaussian, pixel integration and the uniform-pixel
assumption each add 1/12 px^2 per axis, so `HFR_num = 1.17741 sqrt(sigma^2 + 1/6)`
to leading order; the test requires `0 <= HFR_num - 1.17741 sigma <= 2 eps *
1.17741 sigma`, `eps = sqrt(1 + 1/(6 sigma^2)) - 1`; the factor 2 covers the
pixel-phase term of the same order. A source is `saturated` when noiseless
B + S reaches `saturation_adu` within 2 HFR of its centre.

## Metric definitions (units)

Usable pixels: finite and outside every mask. Scalar methods are evaluated as
constant maps. e = B_hat - B_true.

- **bias** = median(e) [ADU]; mean, MAE = mean|e|, RMSE = sqrt(mean e^2), p99|e| [ADU].
- **residual structure**: RMS of e - median(e) [ADU]; **large-scale** = RMS of
  32x32-block means of e - median(e) over blocks >= 50% usable [ADU];
  residual plane slopes from least squares on e [ADU/px].
- **under sources / far**: median e where the noiseless source image exceeds
  1 x truth sky noise / farther than 16 px from any such pixel [ADU];
  e at truth star centres (median, max |e|) [ADU].
- **R error** = median(R_hat / R_true - 1) over usable pixels with R_true > 0
  (dimensionless); p05/p95 of the ratio.
- **matching**: one-to-one greedy (closest pairs first), d <= max(2 px,
  0.5 HFR_true) (10 px for extended sources). **completeness** = matched truth
  / truth (all sources; stars; bright stars with noiseless peak >= 20 x sky
  noise). **purity** = matched / candidates. **false** = unmatched candidates
  off every source footprint (per quadrant too); **fragments** = unmatched
  candidates on a source footprint. Rust detection uses the bridge `catalog`
  when the backend emits one (SEP), else `candidates` (legacy detector).
- **blends** (multi-member truth groups): **merged** = group with a matched
  member and an unmatched member inside that detection's bounding box;
  **split** = truth star with >= 2 candidates within max(3, 1.5 HFR_true) px
  whose nearest truth it is (counts).
- **HFR** of accepted stars matched to truth stars [px]: signed bias
  median/mean, MAE, relative bias median((HFR - HFR_true)/HFR_true), dispersion,
  outlier fraction (|rel| > 0.2), all on *clean* matches (not saturated, not in
  a multi-member blend group); saturated and blend leakage counts.
  Bounded-aperture estimators measure a slightly smaller HFR than the
  total-flux truth for wide-winged PSFs; the oracle row shows that
  definitional part.
- **focus**: per frame, median HFR of accepted stars (Rust: `quality.hfr_px`).
  Hyperbola `a sqrt(1 + ((p - p0)/b)^2)` (Levenberg-Marquardt from the exact
  linearised HFR^2 quadratic) and parabola (numpy polyfit) [focuser steps].
  **shift** = fitted p0 - true p0. Failure: < 4 (hyperbola) / < 3 (parabola)
  valid frames, no convergence, downward parabola, minimum outside the sampled
  range, or fewer than 2 valid frames on either side of the fitted minimum. **Jaccard** = overlap of each frame's accepted truth-star set with the
  frame nearest p0.
- **honest absence** (inputs without usable pixels): true iff no level was
  reported as measured.
- **BGE v2 acceptance metrics** (`metrics.py`, `v2_set_metrics` in
  results.json, used by `acceptance/evaluate.py`): *donut acceptance* =
  truth stars of a population (e.g. isolated with r_out >= 6 px) matched by an
  accepted star (standard matching), pooled over the frames; a frame whose
  detection did not run accepted nothing; skipped frames make the set not
  evaluable. *Close-double rejection* = fraction of truth pairs (e.g.
  separation >= 5 px and flux ratio >= 0.5) with no accepted star within
  separation/2 + max(2, 0.5 HFR_true) of the pair midpoint. *Accepted-donut
  HFR bias* = median (HFR - HFR_true)/HFR_true over accepted stars matched to
  donut truth. *False detections per frame* on starless frames; a frame whose
  detection did not run contributes 0. Sweeps add `frames_noise_measured`,
  `valid_frames_left_right` and the hyperbola p0 shift as a fraction of the
  sweep step.
- **BGE v2 parity** (`cross_implementation.v2`, per SEP variant, and the
  mesh study's `parity_v2`): statuses, reasons (as sets), refinement (exact
  except `invalid_rms_pixels`, within 0.1% of usable pixels), catalog sizes
  (exact and platform-aware: non-deblended objects), gate tallies, gate
  diagnostics, accepted-star sets (positions within 0.01 px).
- **timing**: Python: one fresh process per method, one discarded in-process
  warm-up call, then repeats in that process (warm); wall ms median/p95 and
  peak RSS from getrusage. Rust: one discarded warm-up process, then each
  repeat is a fresh test-binary process (cold process) under `/usr/bin/time`;
  `timing_ms` covers only the in-process background/quality/trailing stages,
  while process wall time and peak RSS include process start, frame read and
  result write. A repeat with a non-zero return code or no fresh output (output
  directories are cleared first) fails the timing row. The host label carries
  the CPU model; the Rust build profile ([profile.release]) is recorded.
  Available-host software timing, not a deployment target.

## Offline aperture comparison

Run the isolated synthetic experiment from the repository root on node01
with the BGE Python environment.

```sh
run=$(python3 -m ml.run_storage bge "ibr80-aperture-$(date -u +%Y%m%dT%H%M%SZ)") || exit 1
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python -m ml.eval.bge.aperture_shapes \
  --out "$run/example" --seed 802812 --draws 3
python -m pytest -q ml/tests/test_bge_aperture_shapes.py
```

Each crop contains one known source on a known sky. The experiment bypasses
detection, background estimation and focus gates. It changes no live setting,
label or historical score. Both arms use the same 3σ core centroid and signed
residuals. The first radius cap is the smaller of 20 px and half the shorter
crop side minus 1 px. The second aperture is four times the first HFR, bounded
below by 6 px and above by half the shorter crop side minus 1 px. The script
checks every whole-pixel result against `rust_compute_hfr_with_sky`, the Python
reference. The fractional arm weights boundary pixels by exact circle–square
area and searches for the first half-flux crossing to 1e-7 px. Negative flux
can yield multiple crossings. A separate check fixes the second aperture to
the whole-pixel choice to isolate its influence.

The default design spans 15 profiles and a 4 × 4 subpixel phase grid. It
integrates each PSF over detector pixels without renormalizing cropped wings.
Profiles include circular and rotated elliptical Gaussians and Moffats, an
asymmetric Gaussian mixture, and seeing-blurred obstructed pupils with and
without vanes. `ideal` uses noiseless bright data with a negligible core
threshold. `core_threshold` repeats it with a 6 ADU noise estimate. `read` adds
Gaussian read noise at that level. `weak` sets nominal peak contrast to 3.5σ
at pixel center, holding flux fixed across phases. Draws repeat across phases
and flux levels within each profile. These are paired measurements with no
shot noise or selection on detection quality.

- **Optical truth** uses the continuous profile's half of total light about
  its noiseless photocenter. The radial integrals are independent of pixel
  overlap. Per-trial crop throughput and continuous fractions at both apertures
  help identify truncation. The latter assume the true center.
- **Sampled truth** uses BGE `numerical_hfr` on the noiseless detector image at
  the true center inside the common crop cap. This target shares the fractional
  arm's uniform-light-within-pixel assumption. Agreement alone cannot establish
  optical accuracy, particularly for undersampled sources.

`trials.jsonl` records every attempt, including refusals and edge clipping.
`summary.json` reports paired counts, one-sided validity, signed and absolute
relative errors, tails and transitions across the strict 10% absolute error
threshold. A zero radius is recorded as unusable. Primary comparisons use
jointly valid trials, including any clipped apertures. A change in absolute
relative error of at most 1e-6 counts as a tie. Phase spans are max minus min
HFR in pixels per profile and draw across all 16 phases. Incomplete paired
sweeps are counted separately. Lower phase variation can coexist with bias.

## Detector-integrated profiles and development focus sweeps

`integrated_profile` fits a compact elliptical Gaussian or Moffat to a
21 × 21 region of an accepted stellar crop. Each prediction integrates
over the detector pixel by 4 × 4 Gauss–Legendre quadrature. The fit uses
the background and noise supplied by the caller. Its HFR is the circular
half-flux radius of the fitted continuous profile. Fits can fail because of
weak signal, a displaced peak, unsupported dimensions, insufficient wings
or residuals. Record those refusals when comparing accuracy. A broad
defocused pupil can have a perfectly usable classical width and no suitable
compact fit.

Run from the repository root using the same Python environment as the
aperture experiment. Use a fresh output path for each study.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m ml.eval.bge.integrated_profile --out "$results/profiles"
cargo test --manifest-path achernar-daemon/Cargo.toml --locked \
  --bin achernar-daemon --no-run
```

Set `binary` to the absolute path of the executable Cargo prints. Both
bridges are test-only. The shell commands below use that same executable for
background measurement and focus fitting. To replay a historical detector,
pass its archived test binary to `--bge-bridge`. The output records both
binary hashes.

```sh
for spacing in 50 25; do
  for seed in 1459447301 1459447302 1459447303 1459447304 1459447305; do
    out="$results/sweep-$spacing-$seed"
    python -m ml.eval.bge.profile_sweeps prepare "$out" --seed "$seed" \
      --step-size "$spacing" --bge-bridge "$binary" || exit 1
    python -m ml.eval.bge.profile_sweeps measure "$out" || exit 1
    python -m ml.eval.bge.profile_sweeps fit "$out" --focus-bridge "$binary" || exit 1
  done
done
```

The 50-step grid is primary. The 25-step follow-up keeps the same field,
tracking, seeing and noise seeds by visit order, with identical central
exposures. Both grids assume the initial estimate lies close to focus.
Compare absolute errors in motor steps and convergence counts separately.
The quarter- and half-spacing diagnostics change with grid spacing.

Each field has seven positions with three exposures each. The experimental
n28g4 Rust sky estimator, detector and quality gates supply the common star
catalog. Every accepted detection contributes even when it has no truth
match. Profile-only drops unsupported widths. The fallback arm retains
their whole-pixel measurements. A separate whole-pixel control uses just
the profile-supported stars. The truth arm is a simulation reference.
The Rust focus agent fits pooled and individual exposure sequences with its
normal position medians, bracketing and confidence checks. Absent widths
stay missing. Any convergence on the empty crossing is a false fit.
The test stops after choosing a position. It cannot qualify a camera,
physical focuser, backlash compensation or final motion verification.

## Coarse-to-fine autofocus on wider starts

Use the same test executable and thread limits as above. Choose a fresh
directory and run each evaluation once, in sequence. They share a frame
cache. `--whole-only` on prepare omits fractional measurements, in which
case evaluate only `whole`. Pass `--replication` to prepare in a second
fresh directory to run the second set of three development draws.

```sh
out="$results/coarse-sweeps"
python -m ml.eval.bge.coarse_sweeps prepare "$out" --fit-bridge "$binary"
for method in whole fractional; do
  python -m ml.eval.bge.coarse_sweeps evaluate "$out" --fit-bridge "$binary" \
    --method "$method" || exit 1
  python -m ml.eval.bge.coarse_sweeps evaluate "$out" --fit-bridge "$binary" \
    --method "$method" --sparse-recovery || exit 1
done
```

The offline planner in `coarse_focus.run_search` requests seven stations
50 steps apart, then new exposures 25 steps apart around the fitted or
repeat-supported minimum. Each sweep uses the Rust FocusAgent bridge.
The final decision requires a supported fine fit. A second check refuses it
when all three widths at another station are smaller than every width
at the station nearest the unrounded optimum. Both stations need complete
measurements. Ties require evidence against both nearest stations. This
check was added after inspecting a failed replication fit, so both draw
sets are development evidence. Failure returns to
the starting position in the simulated path. The planner checks travel
and reserves a return before asking for exposures. It never moves hardware.

With recovery enabled, a failed unbracketed coarse sweep may justify
one new coarse grid centered 250 steps in the direction of decreasing
width. The outer three stations must improve consistently across repeats.
The primary policy requires five repeat-supported coarse stations.
`--sparse-recovery` allows three for the decision to take more exposures
only. The same fine-fit and travel checks apply in both cases.

Each method compares one-pass 50 and 25, coarse-to-fine, and coarse-to-fine
with recovery. The optional run writes to `<method>-sparse`. The 168 starts
cover eight fields, three development draws and offsets 0, ±100, ±200,
±300 from nominal 10,000. Field-specific truth offsets are applied in
rendering and scoring only. Starts on the same field share initial frames
at overlapping positions. Recovery and fine exposures have independent
noise. Inspect `sweeps.jsonl` for individual routes and `summary.json` for
paired outcomes and costs. Count all refusals and all 21 starless controls
separately. Accuracy means within 25 steps of the simulated optimum. The
travel totals exclude backlash, settling and hardware-specific constraints.

## Compare fixed and staged autofocus on paired exposures

Use the same Rust test executable, Python environment and thread limits
as the coarse-sweep example. These commands work from a fresh output
path without precomputed detector results. Each grid uses three exposures
at each motor station. Every evaluation is offline.

```sh
set -e
for cohort in fourth fifth sixth phase pointed flat variable balanced left right \
              variable_balanced variable_left variable_right drawn
do
  dir="$results/paired-$cohort"
  python -m ml.eval.bge.paired_focus --output "$dir" --binary "$binary" \
    --cohort "$cohort"
  python -m ml.eval.bge.relative_focus --original "$dir/original" \
    --measurements "$dir/registered" --output "$dir/relative"
  python -m ml.eval.bge.relative_focus --original "$dir/original" \
    --measurements "$dir/registered" --two-sided --output "$dir/asymmetric"
done
```

The first three sets use three new draws apiece. The `phase` cohort
shifts the entire grid across a 50-step interval, with one shift per
seed. The `pointed` and `flat` variants replace the usual Euclidean
combination of floor width and defocus spread with powers 1.4 and 3.2.
The `variable` variant changes seeing and throughput at each station.
The `balanced`, `left` and `right` cohorts cross three new seeds with shifts of −17, 0
and +17 steps each. They compare equal slopes with mirrored changes of
12% on either side of the true optimum. The three `variable_*` cohorts repeat
the slope comparison under variable seeing and transmission with seven
fresh seeds, one shift per seed. The `drawn` cohort draws a new power
between 1.4 and 3.2 and a signed slope change up to 15% per field and
seed, with another seven grid shifts under variable conditions. Each
draw stays fixed across starts in the same field. Report performance by
seed as well as by start. All are simulated sensitivity tests.
Keep each cohort's cache separate.
The same exposure IDs deliberately refer to a different rendering across
conditions. Within a condition every shared pixel and mask hash must match.

Inspect `paired.jsonl` for routes, acquisition IDs and outcomes, and
`all-models/paired.jsonl` for all conventional fits. The standard
17-position scan uses 50-step spacing. The hyperbola, V-curve and
quadratic fits require at least two supported stations on either side,
five overall, majority support at each used station and R² ≥ 0.60.
The lowest available measurement is an unguarded control.
The staged search and its fine fits run through the Rust FocusAgent bridge.
All comparisons include travel to the landing or restoration to the start,
under limits of 63 frames and 2,100 steps. Inspect refused attempts,
wrong stellar landings and false starless landings separately.

`recovery_width.measure_stage` locates persistent peaks on each acquired
group and estimates a common pixel-integrated Moffat scale per exposure.
The registered variant estimates a common shift, using a flux constraint
from the other exposures. It never borrows frames from a subsequent
stage. The staged retry charges for any additional captures or travel
after the original search fails. The fixed retry reprocesses exactly
the original 51 frames after a refusal. The midpoint diagnostic uses
both 17-station width estimates, declining when the estimates differ
by more than 25 steps and retaining a sole successful estimate. They
share pixels and can make correlated errors. Log-width and two-sided
refits are exploratory. The sensitivity cut applies per width stream,
so its rejection may leave another usable solution.
The `--two-sided` replay also computes the symmetric log-width decision.
`agreement` requires both curve shapes to land within 25 steps of each
other, then takes the midpoint. `symmetric_fallback` also accepts the
symmetric estimate if the two-sided estimate is unavailable. Check
wrong landings and lost support under variable seeing before interpreting
agreement as evidence for accuracy.

The same replay reports `regularized`, a two-sided fit that penalizes
differences in log scale between the two flanks. The assumed standard
deviation for each flank is 0.10 in log scale, giving a standard
deviation of 0.10 × √2 for the difference. The penalty stays out of the
reported R². Both the penalty and 5% fractional scatter in the robust
objective are experimental assumptions. They have no camera calibration.

Use `focus_motion.trace` to audit a saved receipt against a hypothetical
positive approach. `Timing.estimate` models serial exposure, readout,
moves, settling and computation. The play model does not regenerate
the images. Do not reuse fitted widths to claim focus accuracy under a
different backlash history. All starts sharing a field and seed are
correlated. A synthetic 25-step tolerance has no guaranteed physical meaning.

### Weak-star brightness assumptions

```sh
python -m ml.eval.bge.weak_focus "$results/flux-first" --cohort first
python -m ml.eval.bge.weak_focus "$results/flux-second" --cohort second
```

These two independent sets use 21 and 63 development layouts. Each
layout has seven starting positions on a shifted 17-station grid. The
same simulated field, subpixel shifts and atmospheric conditions
support three slope settings, equal and steeper by 12% on either side.
Each pair of methods uses identical image data, persistent tracks,
pointing corrections and a regularized two-sided fit. Only the flux
assumption changes. The registered measurement assumes 10% relative
scatter about the flux estimated from other exposures. The alternative
fits a nonnegative brightness independently in each exposure.

Read each `summary.json` separately. The comparison requires a gain
in correct landings with a positive lower 95% bound, no increase in
wrong landings for any slope, and no decline in total tight landings.
Resample complete layouts including all three settings and all seven
starts, since measurements overlap. This isolates the weak-star
measurement path. It does not model backlash, elapsed time, a fallback
to individual detections or the prevalence of these fields.

### Time-ordered sweeps and a consistent final approach

```sh
python -m ml.eval.bge.trajectory_focus --suite smoke --binary "$binary" \
  --output "$results/trajectory-smoke"
python -m ml.eval.bge.trajectory_focus --suite full --binary "$binary" \
  --output "$results/trajectory-full"
python -m ml.eval.bge.trajectory_approach "$results/trajectory-full" \
  --output "$results/approach"
```

Use `--seeds`, `--fields`, `--offsets` or `--conditions` to shard the
full experiment. Pass all the nonoverlapping output directories to
`trajectory_approach` together. It verifies the complete design and
reconstructs each direct landing before changing the final approach.

The full test crosses eight development draws, eight fields including
a blank crossing, seven nominal starts and eight conditions. A play
operator models zero or 20 steps of backlash with positive-direction
calibration. The initial load and direction of optical drift are balanced
by seed. Weather adds correlated fluctuations of seeing and throughput
with a 30-second time constant. Seeing also has exposure noise in all
conditions. Thermal drift moves the optimum at ±0.08 steps/s. The
optical width follows the original symmetric law to isolate trajectory
effects. These are assumed scales, without physical calibration.

The simulated clock includes movement, commands, settling, exposures
and readout. It excludes computation. The renderer samples at the
exposure midpoint using the applied mechanical position. The planner
receives only commanded positions and width measurements. A retry
pays for the previous return and may reuse frames already acquired
on the same stage and station. The wide methods share one acquisition.
The staged and wide policies share the same underlying field and
time-indexed weather. Different schedules can sample different weather.

The second command-line module changes only the final path, preserving
every exposure. A 25-step minimum positive approach tries to match the
calibrated direction, with 10 and 50 steps as sensitivity checks. An
unavailable approach declines and attempts a return with the original
load. The direct return is the fallback. Every landing uses the true
optimum at the new completion time for scoring. Inspect commanded
and physical errors, refused runs, displaced returns, blank acceptances
and time cost separately. No command goes to hardware.

### Stopping a scan before the last station

```sh
python -m ml.eval.bge.progressive_focus "$results/approach/summary.json" \
  --output "$results/progressive"
python -m ml.eval.bge.tracked_prefix trial "$results/trajectory-full" "$results/online"
python -m ml.eval.bge.tracked_prefix assess "$results/online" \
  --verified "$results/progressive/summary.json" --approach "$results/approach/summary.json" \
  --output "$results/online.json"
```

The first policy reads single-exposure Rust widths from an ascending
17-station scan. A stop requires two consecutive supported prefixes.
For each, the ordinary and regularized hyperbolas must agree within
12.5 steps and both must be near the observed minimum. The latest
fit needs at least seven supported positions, including at least
three on each side. The previously acquired images suffice for the
decision. Full-stack tracking is available only on reaching 51 images.

The second policy also rebuilds tracks on all images acquired so far,
starting at station six. It preserves the single-exposure stop and allows
a tracked stop only if available qualifying single-exposure estimates
do not contradict it. Rerendering checks the hash of each consumed image
against the primary acquisition. Reconstruct the terminal move with the
same 25-step approach. Simulated elapsed time excludes computation.
Separate CPU timing includes registration and the tracked fit on these
small crops. Compare the nominal and combined stress settings. For
sharded inputs run one `trial` per original directory, then pass all
replay directories to `assess` together.

The efficiency check requires at least 10% fewer stellar exposures
than the full scan with no reduction in correct landings, no additional
wrong landings and no false blank decisions. Check tighter errors and
motion as well. These gates describe an experiment, without authority
to move the focuser.

### Backlash, travel and independently rendered image quality

The [terminal replay](backlash.md) keeps the scan fixed and varies the
last motion. The loading experiment changes the gap throughout the scan.
It compares loading the first station and the final approach against loading
only at delivery, including a matched-delay control. The reserve experiment
uses a two-sided fit from already available exposures when the next station
would leave too little travel to approach the estimated target. The ordinary
early-stop check still takes precedence. Refusals count against the optical
success fraction. Blank starts are separate.

Use the matching offline BGE environment. On node01 the following commands
read frozen development records and write to new output directories. The
strict assessment uses independent seeds, a modeled 60-step gap throughout,
65-step approaches, a 2,100-step total budget and at most 51 images per
start. A pass requires an effective area at most 5% above the separately
rendered ideal star at the same time, seeing and subpixel positions.

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
bge=/scratch/achernar_ml_runs/achernar-bge-runs
run=$(python3 -m ml.run_storage bge "ibr80-focus-$(date -u +%Y%m%dT%H%M%SZ)") || exit 1
archive="$bge/ibr80-trajectory"
loaded="$bge/ibr80-scan-preload-dec28"
bank="$bge/ibr80-reserve-validation-dec28"
python -m ml.eval.bge.backlash_study "$archive" "$run/terminal"
python -m ml.eval.bge.reserve_focus "$archive" "$loaded" "$run/reserve"
python -m ml.eval.bge.reserve_focus_validation assess "$bank/regenerated-inputs" \
  "$bank/verified-detector/widths.json" "$run/strict"
python -m ml.eval.bge.reserve_tolerance "$bank/strict-results" "$run/tolerance"
```

Use `regenerated-inputs`, `verified-detector` and `strict-results` together.
The strict replay requires the same source for generation and scoring.
Its sensitivity study binds the exact decision rows and rerenders each
landed star at offsets of 0 and ±1, ±2, ±5 and ±10 steps with the same
delivery time. A pass through a magnitude requires one visit to meet the
area threshold at every sampled signed offset up to that magnitude.
No sign is selected using the true focus. These counts do not bound
unsampled positions or establish a tolerance for a physical drive.

For new acquisition data, use `landing_check prepare ARCHIVE INPUTS` and
`scan_preload prepare ARCHIVE INPUTS` in separate folders. For fresh seed
reproduction use `reserve_focus_validation prepare INPUTS`. Run each with
`python -m ml.eval.bge.<module>`. Measure each set with
`landing_check measure INPUTS BINARY DETECTOR` on a host compatible with
the original Rust test binary. Its digest must match `prepare.json`. The
archived Mac binary cannot run natively on Linux. The large bank used
streamed batches, with matching input hashes and control receipts before
reusing measurements. For the original scan score
`landing_check assess ARCHIVE INPUTS DETECTOR/widths.json RESULTS`, then
`scan_preload assess ARCHIVE INPUTS DETECTOR/widths.json PREVIOUS RESULTS`
using the corresponding inputs and widths for each experiment.
`PREVIOUS` is the prior landing-check result directory. The reserve replay
expects its loaded input tree to have `inputs/`, `detector/widths.json`
and `results/`.

For the installed rig, see the [focuser procedure](../../../tools/focuser-calibration.md).
The physical reference is an observed bracketed scan under load. Synthetic
motor steps have no direct conversion to a particular manufacturer's drive.

The [arrival image check](landing_quality.md) and [two-sided fine focus
study](fine_return.md) reuse the frozen terminal-reserve decisions and
score the first science image. Compare the [one-direction return](monotone_return.md)
on common eligible starts. The [seating repeatability study](return_repeatability.md)
holds the measured decisions fixed while varying the final seating error.

## Development sky and source-width checks

The following commands compare the original SEP reference with experimental
n28 detection, smooth illumination and sampled widths. They run only
development scenes. Use a different output path for each invocation.

```sh
python -m ml.eval.bge.smooth_study "$results/sky"
python -m ml.eval.bge.smooth_study "$results/sky-noise" --refit-noise
python -m ml.eval.bge.smooth_study "$results/sky-stress" --stress --refit-noise
python -m ml.eval.bge.noise_challenge "$results/noise-design"
python -m ml.eval.bge.noise_challenge "$results/noise-repeat" --replication
python -m ml.eval.bge.emission_study "$results/emission-design"
python -m ml.eval.bge.emission_study "$results/emission-repeat" --replicate
python -m ml.eval.bge.emission_study "$results/emission-soft" --soft-reference
```

`smooth_sky.adjust` leaves the current map intact when local continuum
correction has already handled a ridge. Otherwise it tests a robust
low-order fit with distributed tile support, and can separate compact
peaks from large components. At more than 65,536 usable 4×4 tiles, only
the iteratively reweighted fit uses a fixed-seed sample of that size.
Residuals, distributed support, surrounding wings and negative tails
still use the full set. This bounds solve time but still allocates a
full design matrix. `--refit-noise` tests the residual RMS only
on well-supported curved backgrounds with large excess variance. It
requires agreement with the local noise estimate and preserves invalid
support. The profile and annular radius comparisons operate on accepted
crops, including regrouped families. Detector-sampled and optical radii
use different definitions of enclosed flux.

The `noise` field in each nonempty record measures the actual RMS map
on supported, scoreable detector pixels against simulated sky noise.
It includes the fraction below 80% or above 125% of truth. Check these
tails separately for frames that applied and declined the refit.

`sky_support` checks the raw catalogue and accepted focus measurements
after changing the RMS. If there are additions, it requires at least
three previously supported compact reference stars in the same image.
Each added peak must agree with their central concentration and ellipticity.
A failed check retains the entire sky-only extraction, including its RMS.
The reference stars must have a central peak. A hollow pupil cannot
provide that reference.

`noise_challenge` compares sky-only extraction, an unguarded residual
RMS and the guarded result. Each set crosses six seeds, two noise laws,
six backgrounds and six star profiles including blanks. Count unmatched
focus measurements, false raw detections and fragments separately.
An intentionally ambiguous control labels round Gaussian sky knots as
background. Their size matches the nominal stellar profile. Single-image
shape checks cannot establish their origin. These development results
are unsuitable as a live detection threshold.

`emission_study` holds the accepted stars and the global sky fixed. On
compact fields it tries a local plane and a pixel-integrated star profile
together. A clipped 8–11 pixel annulus supplies an initial estimate only.
The fit removes the weighted plane subspace from both the residual and
the Jacobian at each evaluation, so stellar wings can account for the
light initially assigned to the plane. Only the stellar model enters the
reported width. Each change needs three other consistent compact fits,
positive residual illumination, sufficient fitted signal, small residuals
and agreement with the measured center. Unsupported crops keep their
original width. This cannot recover stars lost during deblending.

The design command includes the nonempty original development scenes,
two extra Gaussian sets and a six-profile comparison. The repeat uses
twenty new fields with the same six alternatives. Within each field,
the alternatives share source positions, noise and diffuse emission.
Inspect absolute relative errors and outliers above 50% separately
from the A8 median bias. A method that makes no changes on larger
pupils or mixed profiles provides no evidence of recovery there.

The separate `--soft-reference` contrast holds all earlier compact
corrections fixed. On another twenty layouts it compares the compact
correction with an additional fallback. Only if all supported single
profile radii are above 3.2 and at most 4.25 pixels can the fallback
use a larger reference. It still needs at least three other references.
This experiment substitutes a broader Moffat profile for the sharp
Gaussian. Its before/after counts isolate the incremental benefit.

A8 checks completeness, false detections and width bias on the applicable
pre-existing scenes. Empty geometry is skipped. A9 compares absolute
under-source sky bias with the reference separately at every footprint
size. A missing reference is unevaluable. A lost candidate on a supported
reference fails, even when another comparison is missing. The stress command
changes the illumination while preserving source and noise realizations.
An improved sky metric alone does not imply successful source detection.
These experiments do not run the reserved A7 scenes or replace the
signed evaluation protocol.

### Broad defocused pupils

```sh
python -m ml.eval.bge.pupil_study "$results/pupil-design"
python -m ml.eval.bge.pupil_study "$results/pupil-repeat" --replicate
```

The standalone shape search uses six annular filters, recenters on radial
gradients and integrates the azimuthal median in half-pixel bins. The
measurement rejects masks on the fitted circle and in the interpolation
support. Each surviving radius must have two other compatible candidates.
It is intended for large hollow pupils only. The existing catalogue has a
focus-star cap. Hypotheses here are uncapped after fitting, so compare
matched stars, widths, field support and unmatched candidates separately.
These results do not change the catalogue or drive the focuser.

Each run checks 540 development scenes and 100 station contrasts over 20
additional layouts. A direction requires at least three matched centers,
at least three quarters of all pairs agreeing within 0.75 pixels of the
median shift in half-flux radius, and a shift of at least one pixel.
An artificial field of bright rings can pass the single-frame screen.
Changing the apparent size of those rings can also pass the two-station
test. A coherent change alone cannot establish stellar identity or a
calibrated motor direction.

### Association and duplicate fragments

```sh
python -m ml.eval.bge.pupil_association "$results/recenter-design"
python -m ml.eval.bge.pupil_association "$results/recenter-repeat" --replicate
python -m ml.eval.bge.pupil_pairs "$results/pairs-design"
python -m ml.eval.bge.pupil_pairs "$results/pairs-repeat" --replicate
```

Compare accepted SEP coordinates with the aperture centroid after a
three-sigma subtraction, the annular blend gate's center, and the aperture
center for annulus exemptions only. The `centers` arm also uses independent
geometric fits when three compatible pupils are available. Each control
retains every original width in order. Match to truth once per arm after
all decisions, recording identities gained and lost separately.

Only `refit` changes measurements. It replaces compatible fragments of one
rim with one radial HFR. It leaves conflicted rims and nearby accepted
compact sources alone. Check the blended-pupil and compact companion
controls separately. New matches alone cannot demonstrate a better
focus solution or recover a star that was never measured.

The pairs experiment therefore runs the annular search independently.
Six pairs rotate about fixed midpoints in each field. Their separations
range from 0.65 to 3 outer radii, with equal flux or a 35% companion.
Each member must match a distinct truth for the pair to count. Compare
the first exposure with an independent noise draw, then with one at four
pixels more defocus. Positions and fluxes stay fixed. The repeat checks
motion without changing the underlying size. The growing case tests
whether changing overlap causes mistaken associations. These synthetic
fields change radius while keeping the stellar PSF model fixed.

### Decompose overlapping ring profiles

```sh
python -m ml.eval.bge.pupil_blends "$results/doublets"
python -m ml.eval.bge.pupil_blends "$results/doublets-repeat" --replicate
python -m ml.eval.bge.pupil_blends "$results/controls" --controls
python -m ml.eval.bge.pupil_blends "$results/controls-repeat" --controls --replicate
python -m ml.eval.bge.pupil_companions "$results/companions"
python -m ml.eval.bge.pupil_companions "$results/companions-repeat" --replicate
```

A close companion can illuminate the dark center used by the annular
filter. `pupil_edges` votes inward along local gradients, refines circles
on coherent rays and solves for both radial light profiles and one sky
plane simultaneously. Each profile has one unknown intensity per pixel
of radius. Three weighted least-squares passes limit the influence of
asymmetric features. The solver declines masked support and groups of
more than two. Isolated large and faint pupils can lose support here.

Inspect `precise` in addition to `both_accurate`. Both require a distinct
match for each member with half-flux radius within 10% of truth.
`precise` additionally requires both centers within 1.5 pixels. The usual
radius for matching a large pupil can include the other center's vicinity.
The fixed and varied versions share layouts. Changes in seeing, sky tilt,
noise, vane geometry, brightness and obstruction are drawn once per
varied trio. Pair members in a frame share the same pupil model.

`pupil_companions` keeps the radial results and only adds unambiguous
members of isolated doublets. Its new draws include variable optical
parameters and the same single-frame controls. In `scenes.jsonl`,
`correct` checks the sign of the change. `verified` also requires every
agreeing vote to link the same precisely measured truth across stations.
In `controls.jsonl` check original count, unmatched additions and lost
identities separately. Neither algorithm can prove that a ring is stellar
or resolve every compact source on top of a broad pupil.

### Paired photometry at fixed centers

```sh
python -m ml.eval.bge.pupil_photometry "$results/paired-widths"
python -m ml.eval.bge.pupil_photometry "$results/paired-widths-repeat" --replicate
```

Compare the supplemented list with a version using joint half-flux
radii only when both members of an isolated pair have unique compatible
matches in that list. No centers, identities or detections change. Each
run adds four new layouts and repeats the single-frame controls.
For each of the three images, inspect widths gained and lost at the
10% threshold, alongside precise pairs and the identity check on
all votes supporting a direction. The same method can improve radii
on a crowded scene and still be fooled by nonstellar shells.

### Inspect compact peaks superposed on a ring

```sh
python -m ml.eval.bge.pupil_peaks "$results/peaks"
python -m ml.eval.bge.pupil_peaks "$results/peaks-repeat" --replicate
python -m ml.eval.bge.pupil_reference "$results/peers"
python -m ml.eval.bge.pupil_reference "$results/peers-repeat" --replicate
python -m ml.eval.bge.pupil_reference "$results/confirm" --confirm
python -m ml.eval.bge.pupil_reference "$results/confirm-repeat" --confirm --replicate
```

These mixed scales are a deliberate stress test. A compact object and a
large defocused ring in the same image may have different origins.
A residual cannot be assumed to be a second star at the same focus.

The first study fits a sky plane outside each accepted pupil, subtracts
a radial median and fits one compact candidate with the pixel-integrated
profile model. The noise estimate includes angular variation outside
the candidate. `existing` counts accepted compact measurements from the
development extraction. The result compares sampled HFR with the
pixel-area truth of the compact component. A match requires a center
within 1.5 pixels.

When a bright core hides the pupil's hollow center, the second study
searches unclaimed outer edges. It subtracts a template built from at
least three other compatible pupil images, aligned by center and radius
and scaled by annular brightness. Here `existing` is the first radial
diagnostic. The `--confirm` study uses fresh draws and compares this
combined result with a stricter policy that requires the independent
template inside 0.23 outer radii. A sky gradient can otherwise survive
under the assumed central hole.

Read `protocol.json` for the independent seed batches, then compare
`summary.json` and per-image `peaks.jsonl`. Positions and image noise
are shared within each seed across separation and brightness changes.
The knots control keeps every pixel identical while treating the compact
flux as sky. It demonstrates that the image alone cannot establish
stellar identity. No diagnostic here changes a focus measurement.

### Residual glow, detector motion and faint companions

Use a fresh run directory for each experiment. The
[split-dark comparison](glow.md), [residual check](glow_followup.md) and
[paired pointing experiment](glow_motion.md) distinguish background error,
missed sources and recovered targets. The next comparison retains good
first-frame detections while considering a second pointing near a mask.

```sh
python -m ml.eval.bge.glow_recovery "$run/recovery" --stage validation
```

The [masked rim follow-up](glow_seed_protocol.md) needs the matching
stage's recovery rows to replay decisions. Report fixed, shifted and
co-moving controls separately. An unidentifiable co-moving shape can pass
the same tests as a star. The [guide catalog veto](glow_witness.md)
replays these decisions against independent simulated positions. It can
reject inconsistent motion but cannot identify an exact co-moving alias.

The [pupil coding experiment](glow_identity.md) tests which artifacts can
follow a change to the optical pupil. The [sharp catalog comparison](glow_catalog.md)
uses a separate image and tests the effect of registration error on false
admissions and lost stellar measurements.

For faint companions compare the [two-exposure baseline](companions.md),
[empirical templates](empirical_pupils.md), [sparse peers](sparse_pupils.md)
and [known pointing shift](companion_dither.md). The
[fixed-center width study](companion_width.md) and
[recentered fractional aperture experiment](companion_precision.md)
measure the primary separately from the proposed neighbor. Check both
individual widths and the change across the pair. The
[small-change experiment](companion_direction.md) keeps the estimator
fixed and separates the effects of the decision threshold and support
rule. A gain in photometry alone does not establish a better focus direction.
The [repeat exposure study](companion_repeat.md) compares one and three
exposure pairs near the move threshold on the same synthetic layouts.

## Known limitations

Simulations use Gaussian/Poisson noise, ideal flat fields, analytic PSFs and
no nonlinearity; diffuse emission is declared a source by convention. The
harness acceptance policy differs from the daemon's; compare Rust and Python
HFR rows with that in mind (the `python_sep__*` rows use the daemon's gates).
SEP 1.4.1 thresholds masked pixels of the first image row against their own
noise value, so a negative R there is "detected" (zero flux, NaN centroid);
under `masked_local_v2` the extraction noise of every masked pixel is the
cell floor (spec amendment A-1). No real-camera accuracy is implied.
