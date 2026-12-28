# Primary aperture width after companion subtraction

This offline comparison measures the bright primary at both stations. The uncorrected, analytic-only and peer-guided arms share the same primary anchors, sky plane, usable pixels and fixed aperture. Each arm integrates signed pixel flux and computes a primary HFR from its curve of growth.

The selective arm uses the known detector translation and requires agreement between the analytic and peer-guided companion solutions. Each endpoint must retain 80–100% of its original aperture flux and change by at most 0.65 px in HFR. The change in the two-station HFR difference must stay within 0.50 px. A failed check retains both original measurements.

```bash
python -B -m ml.eval.bge.companion_width_study /path/to/design --draw design
python -B -m ml.eval.bge.companion_width_study /path/to/fresh --draw fresh
```

The measured aperture is compared with the isolated synthetic primary rendered onto those same pixels. Width and trend errors use independent isolated HFR truth. Companion identification and flux accuracy are scored after the decision. The controls include isolated stars, a single-star image, static widths, masked fields, crowded blends, and fixed and co-moving shells. The co-moving shell control tests the unresolved ambiguity between a real stellar pair and a moving feature with the same image morphology.
