# Independent guide-star corroboration for pupil recovery

This opt-in development replay requires corroboration from a separate guide
catalog before accepting second-exposure pupil votes or masked detections.
It consumes the exact archived mirrored seed decisions and preserves
first-exposure measurements. No existing pipeline imports it.

The guide catalogs are **simulated matched positions**, with five external
compact-star IDs in a disjoint reference field. Coordinates are already in
the science detector's coordinate system. The simulation assumes the guide
images provide trustworthy positions and correct identities. It models
independent uniform centroid error bounded by 0.20 px per axis and per
epoch. Only the guide generator sees the injected sky translation.

For each coordinate, intersect the five measured displacements with their
individual ±0.40 px bounds. The resulting rectangle contains the actual
translation if the reference IDs and centroid error bounds are valid.
Require all five distinct, finite matched positions, a nonempty common
intersection, and containment of the guide rectangle in the existing
external pointing prior with 2.50 px radial uncertainty. Require a
pupil-derived refinement inside the same pointing prior. Corroborate when
the pupil translation is inside the guide rectangle padded by 0.50 px per
axis, an allowance chosen for subpixel pupil motion measurement before
scoring. The guard reads positions, the pointing prior and the existing
pupil refinement. It has no input for the science target or the mask.

Run this after obtaining the immutable mirrored seed results.

```sh
python -m ml.eval.bge.glow_witness_study "$results/replay" --previous "$seed_results/mirrored"
```

The replay consumes all 112 cases across eight independent layouts, two
matched detector-strip orientations, and seven scene and motion combinations.
It tests the frozen strict and fallback adaptive policies and includes the
archived mandatory-left control. Archive checksums bind the reviewed raw
rows and protocol. Each policy uses its archived shot and the same guide
noise for an identical layout and dither. Missing catalogs, missing IDs,
nonfinite positions, inconsistent residuals, and coherent guide translations
outside the pointing bound are imposed on the same raw science decisions.
Small differential-motion stresses alter the independently simulated guide
translation and pointing prior by ±0.25 px and ±1.25 px along the x axis
for the exact co-moving alias cases. Their science pixels, catalogs and
decisions remain fixed, so these are conditional replay tests.

The summary separates false field confirmations, wrong paired votes, and
incorrect masked admissions. Exact co-moving aliases have exactly the same
guide observations and decisions as their corresponding stellar controls.
Registration alone cannot establish a pupil's identity. A common coordinate
transform error can produce consistent guide residuals even when the
uncertainty model is wrong. A rejected witness forfeits the new votes and
masked admissions. The replay charges every archived science exposure and
dither, plus two catalogs of up to five guide readings per attempted pair.
Its science exposure cost assumes simultaneous disjoint guide observations.
Physical guide availability, overhead, coordinate transform calibration,
smaller dithers and rotation require separate measurement.
