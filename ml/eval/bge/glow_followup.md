# Residual glow and broad-pupil photometry

Run the two development tracks from the repository root with the pinned BGE
Python environment. Allocate a new store on node01 with `ml.run_storage`.

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m ml.eval.bge.glow_followup "$results/background" --track background --stage validation
python -m ml.eval.bge.glow_followup "$results/pupils" --track pupils --stage validation
```

`--stage design` runs four layouts. The validation runs 12 other layouts, each
with two independent read draws. The output includes the seeds, source and
input digests, per-image or per-pair records, and cohort totals.

## Sky bias with repeated observations

All five A9 footprints use flat and curved detector-glow fields. Within a
layout and read draw they share standardized noise. The comparison uses the
v1 mesh background, the frozen split-dark fit on each image, the fit from the
other independent read, and the fit to the average of the two observations.
The last two methods require one extra read from the same sky, sources and
detector state. The experiment that exchanges individual fits isolates their
paired ordering against the v1 reference. The two images have the same sky
truth so exchanging the fits leaves their pooled bias distribution unchanged.

A9 uses the original strict comparison of absolute median under-source errors.
Read the count alongside the error in ADU. A few hundredths of an ADU matter to
the strict comparison even when an extraction decision stays the same. The
study retains the candidate's fit decision for every frame and falls back to
the observed v1 level when the experimental fit declines.

## Broad-pupil photometry and support

The study includes the 20-pupil r40 footprint and uneven Newtonian pupils of
roughly the same scale. It compares the calibrated SEP extractor on the mesh
scenes, radial and rim baselines, a photometry-only update, and an opt-in
catalog supplement. The supplement tests broad annular and edge-vote proposals
using the coherent visible rim. It checks contrast in seven of eight sectors,
requires at least three agreeing pupil radii, and rejects apertures with more
than 1.5% unsupported area. A small detector gap can leave an aperture usable.
Relevant neighbor areas, masked samples and out-of-frame pixels contribute no
measured flux. The half-flux radius is taken around the signed-aperture flux
centroid. The measured geometry center remains the catalog position. The
photometry-only comparison preserves prior catalog positions and replaces
widths when an aperture measurement agrees within 1.5 px. If it declines, the
previous measurement is retained.

The paired-repeat arms keep measurements whose geometry center and width
agree within 1.5 and 0.55 px respectively across independent images. The archive
reports absolute width and centroid errors, retained and recovered truth IDs,
unmatched detections, and support specifically under detector glow. Each
per-exposure catalog remains a distinct result.

Controls include flat fields, pin and strip masks, a deliberately mismatched
dark pattern, blank glow, incomplete arcs and pixel-identical shells. The
identical shells have the same detector output as the true pupils. This makes
their physical origin unidentifiable even given repeat observations with
independent noise.
