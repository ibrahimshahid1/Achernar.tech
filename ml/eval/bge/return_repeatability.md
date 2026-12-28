# Final seating repeatability for the two-sided focus correction

This replay uses the controlled two-sided IBR-80 records at the 51-frame cap
with the area decision. It preserves each original decision, refusal, probe
image, route and arrival time. On the final loaded return, it adds each integer change
from −5 through +5 to the archived probe bias. Only the two probed arms
experience that change. The direct policy keeps its original arrival and
seating. The unadjusted probe arm replays the same probe schedule and returns
to the original command at its own simulated arrival time.

An optical pass requires at most 5% modeled noise-effective area inflation.
For each preexisting probe-bias envelope through ±5 and ±10, a start passes
only if it passes every combination of the archived bias samples and the
seat-change values inside the tested radius. The primary tally therefore
allows the adverse pair to differ by visit. A separate tally reports the
worst aggregate comparison under each shared bias/change pair. A positive
advantage requires strictly more paired gains than losses among the same
168 stellar starts. The finite grid specifies deterministic stress cases in
synthetic motor steps. Physical repeatability and error frequencies remain
unmeasured.

## Results at 51 frames

Of 192 starts, 168 were stellar and 82 used the optional probe. The counts
below require each stellar start to pass its entire sampled product.

| Extra seat-change radius | ±5 probe bias, corrected | ±5 probe bias, unadjusted | ±10 probe bias, corrected | ±10 probe bias, unadjusted |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 130 | 110 | 93 | 67 |
| 1 | 129 | 109 | 88 | 63 |
| 2 | 122 | 103 | 75 | 58 |
| 3 | 114 | 97 | 63 | 51 |
| 4 | 106 | 95 | 50 | 45 |
| 5 | 95 | 89 | 43 | 41 |

The direct controls passed 114 and 70 starts through ±5 and ±10 probe bias,
respectively. The correction retained a strict advantage through a radius of
two synthetic steps in both products, with 14 gains and six losses through
±5, and 17 gains and 12 losses through ±10. At radius three it tied direct
through ±5 and fell seven starts below direct through ±10. It exceeded the
unadjusted probe route through the largest tested radius in both products.

The worst comparison at one single shared bias/change pair gave a different
result. The direct advantage reached zero at radius one and fell to −1 start
at radius two in both bias envelopes. Thus the visit-wise gains at radius
two describe repeatability for the sampled envelope criterion, while a
strict gain at every shared pair was observed only at radius zero.

## Reproduce

Allocate a fresh SSD run on node01 and use the pinned BGE environment with
the captured source tree.

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
base=/scratch/achernar_ml_runs/achernar-bge-runs
strict="$base/ibr80-reserve-validation-dec28/strict-results"
controlled="$base/ibr80-fine-return-20261228T221401Z/controlled/first"
python -m ml.eval.bge.return_repeatability_study register "$run/registered.json"
python -m ml.eval.bge.return_repeatability_study run "$strict" "$controlled" "$run/registered.json" "$run/development"
python -m unittest -v ml.tests.test_bge_return_repeatability
```

The reference run is
`/scratch/achernar_ml_runs/achernar-bge-runs/ibr80-return-repeatability-20261228T224235Z`.
The protocol locks the input files, code and criteria before evaluation.
At zero additive change, the replay verifies every archived direct and
probed grade used and both paired bias-envelope summaries.
