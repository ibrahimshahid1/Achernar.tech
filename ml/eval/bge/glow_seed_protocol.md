# Mask-normalized pupil seed follow-up

The opt-in planner preserves every provisional rim emitted by the existing
glow recovery study. When that list is empty and a calibrated first image and
three consistent peer radii are available, it tries three radially symmetric
annular contrasts. Each core, rim, and collar mean is normalized by its own
observed support. A candidate must be near the detector exclusion and away
from a measured primary position.

The fallback reuses the existing partial-edge fit. If the response peak fails
that fit, it tests equal 4 px displacements on both axes using the same
observed-edge criteria. When individual edge rays are too weak, a provisional
seed can also come from pooling the locally observed ring and edge contrast
across at least six of eight angular sectors. The provisional geometry is
tested on a bounded center and radius grid. A fallback rim can support
recovery only through a unique association within 5 px after an independent
paired translation confirmation. The wider radius accommodates uncertainty
in the partially observed first-exposure center. The second exposure must
still supply an accepted pupil measurement. Frozen proposals keep their
existing association criteria. The calibrated-sky guard and first-exposure
photometry remain part of the existing pipeline.

```sh
python -m ml.eval.bge.glow_seed_study "$results/design" --stage design --previous "$original_recovery"
python -m ml.eval.bge.glow_seed_study "$results/replay" --stage validation --previous "$original_recovery"
python -m ml.eval.bge.glow_seed_study "$results/mirrored" --stage mirrored
```

The archive replay verifies the original receipts and compares the fixed-side
outcomes on the exact archived inputs. The separate development stage uses
eight unseen layouts. It reflects the detector strip about the selected
synthetic pupil and preserves all underlying images for each potential
dither. The launcher verifies the image identity for both strip orientations.
The observations share a physical layout and read draws across a reflected
pair. Use the eight layouts as the independent sample count.

The study reports recovered pupils, retained total measurements, extra
exposures, displacement, and incorrect confirmations. The fallback performs
18 convolutions per eligible empty-proposal field. The planning tally counts a
local edge fit or a sector-grid evaluation as one attempt. Resizing
detector-fixed shells, masked blanks, and the exact co-moving alias retain the
same paired controls. The mirrored stage also renders a resizing shell field
that moves 4.2 px short of the true left dither. Shape and motion remain
ambiguous for the pixel-identical alias.

Each run labels the frozen policy as `baseline` and the experimental policy as
`candidate`. The archived `replay-*` results tested normalization alone,
`recheck-*` added the symmetric center recheck, and `sector-*` added pooled
edge evidence while keeping the 3 px association. The `paired-*` and
`mirrored` receipts evaluate the unique 5 px association for provisional
fallback rims. The original archived misses informed these trial design
choices. Assess generalization on the unseen mirrored layouts.
