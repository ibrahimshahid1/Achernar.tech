# Companion checks with a known detector translation

The wrapper applies an independently supplied detector translation when associating bright anchors and donor tracks. It requires at least three mutually unique bright anchor matches. The sparse one-track verifier still receives the original detector pixels at both stations. An accepted companion must agree with the supplied translation within 1.35 pixels.

```bash
python -B -m ml.eval.bge.companion_dither_study /path/to/dither-development
```

Each layout renders two exposures. Undithered and dithered stellar trials share the first image. The stationary-shell controls share both images and vary only the supplied translation. The other layouts include co-moving shells, stationary faint features next to moving primaries, an incorrect translation, finite pointing error, masked pixels, and crowded blends.

The study reports wrong anchor links and companion matches separately. It also records the contamination energy and direct primary-aperture flux bias after synthetic companion subtraction. The measured processing cost covers detection and verification for each two-exposure trial. The study uses a supplied synthetic translation and runs offline.
