# Empirical pupil templates

This offline comparison searches for a faint companion near a bright pupil registered across two exposures. Each exposure supplies its own template. The radial and edge detectors must both support a bright, isolated peer. A local background fit and a clean footprint screen its stamp. The template excludes any peer whose stamp could overlap the entire target search footprint at either the primary or the companion position.

At each station, at least six eligible peers form two disjoint donor stacks. One stack proposes a companion from pixels outside the bright pupil. The other confirms it and refines its center and radius. Both stations must support the companion in two exterior half-planes, agree on its position and relative radius, and have consistent primary-to-companion flux ratios. HFR for an accepted companion comes from the fitted template scale.

## Development comparison

```bash
python -B -m ml.eval.bge.empirical_study /path/to/repeat --draw repeat
python -B -m ml.eval.bge.empirical_study /path/to/fresh --draw fresh
```

The repeat uses the same asymmetric science images at flux ratios 0.06 and 0.12 and separations of 0.45, 0.65, 1.0 and 1.8 pupil radii. It compares the original frames with a same-station calibration region added beyond the science footprint. The original science pixels are identical in both variants. The fresh layouts use different synthetic development seeds and include a single star, fields with absent companions, crowded triples, and nonstellar changing shells.

All three arms use the same inputs within each comparison. The existing paired radial fitter retains its ordinary decisions. Both new arms add proposals from donor-based companion searches, one with the angular structure of the peer stacks and one with their radial average. Recall uses every expected companion at the first and second stations. An added hypothesis confirms only when it matches the same faint source within 1.5 pixels at both stations. The changing-shell control uses deliberately stellar-looking nonstellar signals to test the limits of this image-only identification.
