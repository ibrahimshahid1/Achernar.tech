# Image-only confirmation of a focus landing

This development study keeps the strict IBR-80 scan decisions and applied
arrival times fixed across 192 starts in eight seed groups. It measures a
fresh one-second exposure at each archived 0, ±5 and ±10 step residual.
The arrival exposure shares the renderer, midpoint, seeing and tracking draw
with the corresponding signed-residual optical grade. The sensor image also
includes modeled transmission and noise. The grade uses noiseless profiles
at the applied position and the modeled optimum. A pass requires median
noise-effective area inflation of at most 5%. The measurement sees raw
pixels, exclusions and calibrated detector gain.

The reference is the station with the lowest median frozen HFR among the
stations actually consumed by each arm. It needs measured HFR in at least
two of its three original exposures. All three original images can establish
a reference track. The confirmation uses three or more spatially matched
stars with consistent relative flux. It compares signed-aperture HFR,
noise-corrected equivalent area, and the fraction of flux in a fixed
1.5 px core. Each feature is the median of per-star relative changes.
Both fixed cutoffs and a leave-one-seed-out threshold are reported. The
latter uses candidate-arm rows from the other seven seeds and limits false
flags to 5% of their supported good landings. Records distinguish upstream
declines, unsupported confirmations, measured flags and unsafe deliveries.

## Results

All eight seed folds selected the same thresholds of +25% equivalent area,
+12.5% HFR and +12.5% inverse core concentration. The area rule yielded the
following results for the terminal-reserve candidate across 168 stellar
starts at each signed residual.

| Residual steps | Good before | Optical misses before | Misses flagged | Good flagged | Good unsupported | Good delivered | Misses delivered |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| −10 | 101 | 54 | 2 | 3 | 19 | 79 | 50 |
| −5  | 136 | 19 | 0 | 2 | 19 | 115 | 17 |
| 0   | 152 | 3  | 0 | 1 | 20 | 131 | 2 |
| +5  | 132 | 23 | 0 | 3 | 19 | 110 | 21 |
| +10 | 88  | 67 | 3 | 2 | 18 | 68 | 61 |

All landed pupil cases had comparison support. At −5 and +5 the calibrated
area comparison flagged zero of 14 and 19 pupil misses. At −10 and +10 it
flagged one of 39 and zero of 40. Even with a zero cutoff, all three metrics
flagged zero asymmetric-pupil misses at each signed residual. The selected
50-step reference station was a median 21 steps from the archived asymmetric
landing command. A landing can look sharper than that coarse sample and
still miss the optical criterion. In the obstructed +10 stress, zero cutoff
flags 12 of 24 misses by area and 13 of 24 by HFR. Across stellar families
at nominal residual, the same zero area cutoff flags 30 good landings and
zero of three misses, while 20 good landings lack confirmation support.

One additional exposure and readout costs a modeled 1.5 s per attempted
confirmation with zero added motion. Each arm has 56 accepted visits that
already used all 51 scan exposures. Requiring confirmation within that
existing cap further reduces the candidate's nominal good deliveries to
83 of 168 stellar starts. The run quantifies image-level feasibility in
the synthetic bank. Physical acquisition and transfer to the rig remain
unmeasured.

## Reproduce

Use a fresh node01 SSD run with the pinned BGE Python environment. The two
input runs are read-only. The driver checks their archived signed grades,
strict scan rows, verified detector aggregate widths and frame manifest.
Input pixels used in the comparisons are verified against manifest hashes.

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
base=/scratch/achernar_ml_runs/achernar-bge-runs
python -m ml.eval.bge.landing_quality_study \
  "$base/ibr80-reserve-validation-dec28" \
  "$base/ibr80-reserve-tolerance-dec28/results" \
  "$run/development"
python -m unittest -v ml.tests.test_bge_landing_quality
```

The reference run is
`/scratch/achernar_ml_runs/achernar-bge-runs/ibr80-landing-quality-20261228T220800Z`.
Its development output includes case-level image digests, preserved scan
decisions, independent scores and the detection tradeoffs by arm, seed, field
and residual. Confirmation images are reproducible from the archived scene
renderer and recorded exposure midpoint.
