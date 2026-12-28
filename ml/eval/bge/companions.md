# Development companion photometry

The station comparison estimates changes in half-flux radius (HFR) for resolved hollow pupils. Both exposures need the same detector grid and a Boolean exclusion mask for unusable pixels. A shared measured star registers each candidate doublet across stations. An isolated doublet needs at least one candidate center for each component across the two images.

`companions.Exposure.measure` runs the existing radial and joint detectors. `companions.compare` then fits two independent radial profiles and a local sky plane in each exposure. A missing center can seed a fit in the other image using the shared star's displacement. Each image must independently support both profiles. The fit checks the full footprint, the robust residual, and flux and HFR from disjoint pixel subsets. A bounded correction can improve each center when the outer rim supports it.

The paired fit is accepted when each component's flux ratio between stations falls in the reciprocal bounds of 1.45 and the ratio of those two flux ratios falls in the reciprocal bounds of 1.30. These are exploratory thresholds for synthetic development exposures. Transparency changes and fading stars can remove otherwise useful width votes. In the fallback arm, an unsuccessful profile fit can retain existing observations made by the same detector at both stations. The strict arm drops those votes. Both arms drop pairs with contradictory flux measurements.

## Run the development comparisons

From the repository root, use an environment with NumPy, SciPy, and the existing BGE evaluation dependencies. The output directories must be new.

```bash
python -B -m ml.eval.bge.companion_study /path/to/design --draw design
python -B -m ml.eval.bge.companion_study /path/to/repeat --draw repeat
python -B -m ml.eval.bge.companion_study /path/to/archive-replay --draw archive --archive /path/to/photo-detail.json
python -B -m ml.eval.bge.companion_diagnostic /path/to/repeat /path/to/repeat-diagnostic.json
python -B -m ml.eval.bge.companion_rescue_study /path/to/rescue-evaluation
```

The study reports the supplemented baseline, published paired widths, a symmetric update to the published rule, and forced photometry with and without same-detector fallback. It audits first- and second-station detection, astrometry, width, flux, and cross-station identity. Growth verification requires agreement from accurate matched stars. The magnitude check also requires the reported change to fall within 0.75 pixels of the simulated change. The constant-width, declining-flux, blank, and nonstellar shell controls report positive decisions and refusals separately. A changing shell with the same appearance as a stellar pupil tests the limits of shape-based identification.

The diagnostic supplies exact synthetic coordinates and radii for secondaries missed at both stations. It estimates photometric feasibility conditional on known geometry after the policy comparisons have run. Both commands are offline research tools.

The rescue selector retains the published result when it reports a small change or when the two estimates agree within 0.75 pixels. A replacement requires same-direction agreement with the conventional estimate and consistent changes from at least three distinct doublets. With no returned estimate from either conventional method, a rescue requires agreement from at least five doublets. Each supporting doublet must have both components agree with the proposed station change. The rescue study uses separate synthetic development seeds to compare the selector against published widths and unconditional paired fitting.
