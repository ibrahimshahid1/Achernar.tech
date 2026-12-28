# Independent aperture flux and primary width

The comparison replays the earlier synthetic width study and measures the same primary on the original image and after accepted companion subtraction. Each image gets a four-way diagnostic. The center is either the original geometric detector fit or a bounded signed-flux centroid, and the aperture uses either pixel centers or exact circle–pixel overlap.

Two research routes retain the selective subtraction's aperture flux. The raw-width route uses fractional integration on the original image with its original center. The recentered route integrates the corrected image about its own signed-flux centroid. It requires support at both stations and applies the existing 0.65 px endpoint and 0.50 px trend bounds. If a width check fails, both stations retain their original widths. The routes preserve original measurements where the companion subtraction was declined.

```bash
python -B -m ml.eval.bge.companion_precision_study /path/to/replay --draw replay
python -B -m ml.eval.bge.companion_precision_study /path/to/fresh --draw fresh
```

Counterfactuals use the isolated noiseless primary, the exact original noise realization, and the original estimated sky. These images are evaluated after the measurement and matching decisions. Each step in the ladder estimates the effect of one change in that order. Centering, noise, blending and pixel integration can interact, so the individual absolute errors do not add. The image comparison measures residual companion energy within the original aperture. The fresh controls retain the co-moving shell ambiguity and use a held-back synthetic seed pair.
