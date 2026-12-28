# Sparse pupil templates in native science fields

This development experiment uses the science detector region with its naturally available bright peers. A peer has to pass both existing shape detectors and the isolated-stamp checks. Its complete stamp must clear the target search footprint. The two station observations of the same physical peer count as one track.

The search tests budgets of one, two, three, or five structurally supported peer tracks, using the nearest eligible tracks, with preference for tracks available at both stations. Nonoverlapping track groups form the proposal and verification templates. Each group pools a shrunk first angular harmonic after robust radial normalization. The templates retain each station's radial shape when that station supplies a peer. A single track uses a fixed annular verification profile. A donor-free control uses fixed proposal and verification annuli and the same blind search on the two exposures.

Each accepted hypothesis has two-station astrometry, exterior signal in two half-planes, and consistent photometry across the two template checks and station positions. The study counts refusals and measures time before evaluation. The accepted measurement can render a smooth companion model from its estimated center, scale and flux.

```bash
python -B -m ml.eval.bge.sparse_study /path/to/native-repeat --draw repeat
python -B -m ml.eval.bge.sparse_study /path/to/native-fresh --draw fresh
```

The repeat reuses asymmetric development images. The fresh run uses separate synthetic seeds and includes single-star, absent-companion, crowded, and changing-shell controls. Recovery requires the same faint identity within 1.5 pixels at each station. Image evaluation compares the original detector image and the image after accepted-model subtraction against the synthetic image with the planted faint sources removed. The score keeps detector noise and the rest of the field fixed, and reports collateral subtraction in cases with zero planted companion flux. All measurements are for offline research.
