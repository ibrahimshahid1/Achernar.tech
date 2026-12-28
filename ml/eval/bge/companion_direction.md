# Close two-station width decisions

The study uses frozen primary width and companion subtraction methods on the same measured anchors. The practical rule requires a median HFR displacement of at least 0.20 px, at least three matched tracks and three-quarter agreement within 0.30 px of the median. The legacy comparison uses 1.00 px and 0.75 px for the two tolerances. Direction describes isolated stellar HFR growth or shrinkage.

```bash
python -B -m ml.eval.bge.companion_direction_study /path/to/seed-a --seed 1726478301
python -B -m ml.eval.bge.companion_direction_study /path/to/seed-b --seed 1726478302
```

Asymmetric pupil radii of 18, 26 and 34 px are crossed with companion flux fractions of 0.06 and 0.12. Each base layout is rendered with radius steps of 0, ±0.25 and ±0.33 px. The same first exposure and later noise realization are reused across its five steps. Companion-free controls preserve the same primary positions, radii, background and noise. The two seeds provide 12 distinct base layouts.

Output distinguishes observed holds, inadequate agreement, inadequate track counts, correct moves, wrong signs and false moves. The practical truth label uses median isolated stellar HFR change. Continuous track and field errors use the same verified primary identities at both stations. Matched layouts share geometry, so these counts describe the experiment's cases. The controls include fixed and co-moving shapes, masks and crowding. All trials use synthetic development exposures.
