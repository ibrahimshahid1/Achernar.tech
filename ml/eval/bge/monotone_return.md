# One-direction focus return

The optional policy acquires three one-second exposures at each of
(x-24), (x-15) and (x-6), where (x) is the archived terminal-reserve
command. It approaches the first station on the loaded increasing flank
and continues only in that direction. Each attempt reserves nine exposures
and enough travel for every possible delivery within the 2,100-step cap.
The primary exposure cap is 51 and the secondary cap is 60. If preflight
declines or the optical measurements lack support, the policy lands at
(x) using the usual loaded approach or continues there from the last probe.

The decision fits a quadratic to the median normalized area or squared HFR
of at least three spatially matched stellar tracks. The curvature threshold
is the two-sided policy's threshold scaled by the square of the step-spacing
ratio. The proposed command is bounded to ([x-6,x+16]), and at least 75% of
individual tracks must predict improvement at that command over (x).
Thresholds and the source and comparison digests were registered before scoring.

The stable runs model a constant additive residual through the loaded approach
and delivery. Two sensitivity arms vary the residual after (x-6) by one step
per three commanded steps, capped at four in either direction. The stress
also applies to direct and unadjusted landings in their corresponding frames
of reference. The decision uses only measured stars. The scorer evaluates the
declared optical area criterion at the modeled arrival midpoint.

Comparisons use all 168 stellar starts, with a second tally restricted to the
visits where both optional policies acquire nine extra frames. Controls are
the archived direct terminal-reserve delivery, the original scan policy,
the unchanged command at the corrected arrival time, and an actual simulated
probe route that advances to the unchanged command. The matched two-sided
comparison uses the archived stable-seat grades. The nine exposure and
readout cycles alone take 13.5 s. Scout movement, per-command settling and
the final advance are charged by the serial motion simulator.

## Results

A start passes an envelope if every sampled offset in it has at most 5%
optical area inflation. The stable-residual results under matched caps were

| Policy | Cap | Nominal | Through ±5 | Through ±10 |
| --- | ---: | ---: | ---: | ---: |
| Original scan, direct | Both | 137 | 102 | 62 |
| Terminal reserve, direct | Both | 152 | 114 | 70 |
| Two-sided area | 51 | 153 | 130 | 93 |
| One-direction area | 51 | 147 | 113 | 71 |
| Two-sided HFR | 51 | 153 | 127 | 89 |
| One-direction HFR | 51 | 149 | 114 | 70 |
| Two-sided area | 60 | 153 | 144 | 108 |
| One-direction area | 60 | 145 | 110 | 68 |
| Two-sided HFR | 60 | 153 | 141 | 104 |
| One-direction HFR | 60 | 147 | 110 | 68 |

Both optional approaches probed the same 82 starts at cap 51 and the same
139 at cap 60. Within those equal-exposure groups at cap 51, area passed
60/82 through ±5 for one-direction and 77/82 for two-sided. For nominal
area landings in that group, the one-direction route saved a mean 0.62 s,
148 commanded travel steps and two reversals relative to two-sided probing.
It added a mean 14.35 s per probe visit relative to the direct policy.
The one-direction 51-frame area result through ±5 was 113/168 with a
constant bias, 110/168 with rising bias and 113/168 with falling bias. The
corresponding unadjusted probe controls passed 113, 105 and 112 starts.
Hardware timing and the forward-seat assumption remain unverified.

## Reproduce

On node01, allocate a fresh SSD run and use the captured source tree with the
pinned BGE Python. The archived strict and two-sided outputs are read-only.

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
base=/scratch/achernar_ml_runs/achernar-bge-runs
strict="$base/ibr80-reserve-validation-dec28/strict-results"
paired="$base/ibr80-fine-return-20261228T221401Z/controlled/first"
python -m ml.eval.bge.monotone_return_study register "$paired" "$run/registered.json"
python -m ml.eval.bge.monotone_return_study run "$strict" "$paired" "$run/registered.json" "$run/development"
python -m unittest -v ml.tests.test_bge_monotone_return
```

The reference run is
`/scratch/achernar_ml_runs/achernar-bge-runs/ibr80-monotone-return-20261228T223131Z`.
The visit records include probe midpoints, image digests, commanded paths,
reversal counts, decisions and independent optical grades.
