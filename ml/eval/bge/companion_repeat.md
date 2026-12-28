# Repeat exposures at the companion move threshold

This development study asks whether three independent exposure pairs reduce errors around the 0.20 px HFR move threshold used in the [close two-station width study](companion_direction.md). It compares uncorrected, separate and recentered widths from the existing estimators. Eight fresh layouts cover 18–34 px pupil radii and companion-to-primary flux ratios of 0.06 and 0.12. An isolated-primary control shares each layout, sky and primary photon draw with its blended view. The trials include no focus change, growth and shrinkage.

Each pair has distinct photon and read draws at both stations. The second, third and first pairs use the same positions, PSFs, fluxes, background and focus settings for a given case. The simulated camera has 1.65 electrons/ADU gain, 8 electrons read noise and a 900 ADU pedestal. The companion adds its own Poisson shot noise. Each epoch and layout reuses its random stream seed across the focus-step variants. Count layouts as the independent units.

Each pair uses the original dither matcher. Cross-repeat tracks require a unique measured counterpart within 1.35 px at both endpoints. One comparison uses the original first-pair roster. A second compares the first pair and the average of three changes per track on the same common roster and applies the unchanged direction rule to both. Matching, width correction and decisions use measured pixels and the specified dither. Simulated optical truth first enters when assigning the move/hold label and validating track identities. The common-roster comparison conditions on repeated detection and is retrospective. The native first-pair comparison exposes any roster cost.

For each case with at least three common tracks, the analysis takes the median measured change separately in each repeat. It estimates the noise component as the sample variance across those three field medians. The estimate of repeatable squared error subtracts one third of that variance from the squared error of the three medians' mean. The decomposition describes individual field-median error on the matched synthetic cases. Move/hold outcomes are counted separately, because averaging each track and then taking the field median is a different estimator.

```sh
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run=$(python3 -m ml.run_storage bge ibr80-companion-repeat-$(date -u +%Y%m%dT%H%M%SZ))
python -B -m ml.eval.bge.companion_repeat_study "$run/results" --workers 4
```

The run is under `/scratch/achernar_ml_runs/achernar-bge-runs/ibr80-companion-repeat-20261228T222225Z` on node01. Its Python and JSON base snapshot is commit `04c5c15c4812c33d2ba875ee29571636e939d347`. The run includes its Slurm replay script, protocol, per-case decisions and source and output hashes.

## Results

Node01 job 4990 completed with 144 cases. All six original tracks per case survived across all three pairs in both views, so the native and common-roster first-pair decisions agreed. The estimates below use the 36 blended cases within 0.05 px of the threshold.

| Width route | Correct with one pair | Correct with three pairs | Width-change MAE (px), one → three | Estimated share of one-pair squared error from exposure noise |
| --- | ---: | ---: | ---: | ---: |
| Uncorrected | 29/36 | 30/36 | 0.01336 → 0.01185 | 64% |
| Separate | 32/36 | 34/36 | 0.00987 → 0.00734 | 88% |
| Recentered | 32/36 | 34/36 | 0.00930 → 0.00759 | 90% |
| Isolated controls, all three routes | 29/36 | 30/36 | 0.01630 → 0.01278 | 68% |

The 20 blended moves just above 0.20 px improved from 14 to 16 correct without correction and from 16 to 18 with either correction. Among the 16 cases just below the threshold, uncorrected false moves increased from one to two. Both corrected routes held all 16 with either exposure count. Isolated controls gained three correct moves above the line and added two false moves below it. Each width route held all eight stationary cases and correctly moved in all 28 cases farther above the threshold in each view.

The blended below-threshold cases had absolute optical HFR changes of 0.167–0.176 px. The above-threshold near cases span 0.202–0.250 px, so this experiment resolves the immediate threshold more closely on the move side. The repeatable error term includes fixed centroid, aperture and sampling effects under the modeled scene, along with any repeatable subtraction error. The experiment assumes known dither and fixed seeing, flux, and geometry across the three pairs. Real sequences still require testing under changing seeing, drift and focus settling. The comparison uses six exposures instead of two.
