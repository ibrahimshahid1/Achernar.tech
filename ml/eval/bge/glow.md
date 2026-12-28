# Dark-assisted background and pupil study

Run the two development tracks from the repository root in the pinned BGE
Python environment. Each command writes to a new directory.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m ml.eval.bge.glow_study "$results/background" --track background --stage validation
python -m ml.eval.bge.glow_study "$results/pupils" --track pupils --stage validation
```

Use `--stage design` for a four-layout run. The validation stage uses 12
different layouts with two independent read draws per layout. Both tracks save
the input and source inventories, paired frame results, and cohort summaries.

## Background levels

The study uses the five existing A9 source footprints on flat and glowing
backgrounds. Within a layout and draw, every footprint and sky uses the same
standardized noise. For each footprint, the score is the median signed sky
error under usable source pixels. The strict comparison against the Python v1
reference counts every increase in absolute error, including sub-ADU changes.
The paired changes are recorded separately by layout. The two draws and the
five footprints within a layout share simulated conditions.

Two independent eight-frame dark means supply the detector pattern. The study
simulates an amplitude difference of ±25% and offsets of 8–17 pixels on each
axis between the reference pattern and the science exposure. The calibrator
checks the dark means for consistent structure, fits amplitude and a bounded
translation in science pixels, and verifies a residual plane across the field.
It tests both interleaved tile groups with a common source wing mask. The mask
excludes neighborhoods around bright residuals using 12, 8 or 4 pixels of
clearance, depending on distributed background support. A supported plane can
also be used without dark subtraction. An unsupported fit falls back to the
existing estimate. The existing science RMS and invalidity map are preserved
for the level-only extraction comparisons.

The existing guarded smooth-sky estimate and the v1 reference are measured on
every science input. The fixed-dark arms also run the smooth level estimate
with unregistered and independently simulated contemporaneous dark means.
Level error, RMS ratio, matched stars, extra focus detections and extraction
fragments are reported separately.

## Broad pupil hypotheses

The pupil scenes use the geometric Newtonian renderer with varying obstruction,
seeing, vane angle, mild asymmetry, field position and brightness. The study
compares the existing annular detector on raw, dark-subtracted and calibrated
images. The oracle uses the simulated background to show the effect of residual
sky error. Tests of peer-based recovery use the same annular geometry with a
lower proposal threshold, at least three agreeing bright pupils, and positive
ring contrast against both the core and outer sky in seven of eight sectors.
The supplemental catalog preserves previous centers and widths. Masked pixels
are excluded from both geometry and photometry. A separate comparison averages
two independent exposures on the same pixel grid.

The pupil summary separates overall matches, true pupils in the glow footprint,
extra hypotheses, and accurate matches. An accurate match has at most 1.5 px
center error and 10% absolute half-flux-radius error. The glow footprint includes
a pupil when at least a quarter of its disk overlaps detector glow above 15% of
its peak. Flat and optical controls use the corresponding footprint from the
paired glowing field. Synthetic truth is used only for scoring and the
explicit oracle comparator.

The controls include masked pupils, blank diffuse structure, optical ridges and
shells rendered with the same shapes as the pupils. Static image morphology
cannot distinguish identical shells from stars. Detector-fixed glow and a
coincident optical pattern can also have identical science pixels. The dark
calibrator therefore requires independent detector provenance and uses the
scientific frame to check the model's applicability. This simulation provides
no release result for hardware, live focus decisions or reserved evaluations.

## Paired focus and pointing observations

```sh
python -m ml.eval.bge.glow_pairs "$results/pairs" --stage validation
```

Compare an independent repeat, a small change in pupil radius, a known dither
of 41–45 px horizontally, and the two changes together. Each pair uses two
exposures. The second exposure has independent read noise, seeing and
transmission. The detector-fixed glow and mask stay on the original sensor
coordinates. The simulated dither has up to a quarter-pixel landing error on
each axis. The matcher uses the command and allows a 3 px association radius.
Width-change votes use the existing coherence check. Dither-only votes require
the associated widths to agree within 0.75 px in at least three pairs and at
least three quarters of associations.

Once the field is confirmed, a newly visible pupil can be flagged where its
mapped first-exposure aperture intersects the mask. That hypothesis carries a
single measured width. The study reports it separately from paired votes. The
controls include fixed shells, resizing shells that stay fixed on the detector,
blank images with and without a mask, and a paired alias whose pixels match the
stellar pair at both exposures. The alias has the same measured decision by
construction. Its underlying origin is unidentifiable from the image pair.
