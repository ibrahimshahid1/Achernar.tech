# Paired broad-pupil motion with a severe detector mask

Run the study from the repository root in the pinned BGE environment, using a
new run directory on node01.

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m ml.eval.bge.glow_motion "$results/motion" --stage validation
```

The study renders two independent exposures for each broad Newtonian field.
The detector glow and a 13-pixel-wide strip remain fixed on the detector. A
simulated dither displaces the field 42–46 px horizontally with a small vertical
component. Focus observations change the pupil radius by approximately 4 px.
The paired matcher receives an external pointing estimate with controlled error
and a declared error bound. The broad method can refine that estimate from at
least three coherent geometric centers. It retains the external estimate when
the match is unsupported, incoherent, or outside the bound. Three error bands
test the fixed and refined estimates against the same image pairs.

A field can confirm a newly visible pupil whose mapped aperture intersects the
first mask. It contributes one measured width and is recorded separately from
paired width votes. The report tracks matches, wrong votes, unpaired candidates,
and accurate pupil measurements at each exposure. Each pair costs one extra
exposure, with the commanded displacement recorded in pixels. The focus-change
value is a simulated optical radius change.

The controls include unmasked fields, fixed shells, resizing shells with fixed
detector centers, masked blanks and a pixel-identical co-moving alias. The
co-moving alias produces the same decisions as the stellar field, so its origin
is unidentifiable from the pair. All inputs are synthetic development scenes.
