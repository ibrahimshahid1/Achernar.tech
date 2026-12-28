# Terminal focuser backlash sensitivity

The IBR-80 replay keeps each archived scan and autofocus decision fixed. It compares the tracked early stop, ordinary wide retry, and staged retry on the same eight seeds, seven stellar fields, and seven starting offsets. The starless field is a separate false-landing check. The primary comparison uses the combined seeing, drift, and backlash condition. The original ideal condition is a reference.

At the end of the scan, the archived command and applied position initialize a play operator. The positive loaded flank defines the focus axis. A move to `x` leaves the applied position in `[x, x + g]`, where `g` is the actual terminal gap. The combined-condition scans retain their original 20-step gap. The terminal model independently tests 20, 40, and 60 steps and preserves the scan-end applied position when the gap changes. The model assumes the positive loaded flank stays fixed. The effect of a larger gap throughout the scan remains unmeasured by this experiment.

The approach uses only commands and a chosen preload distance. The geometric model predicts full positive loading if the final positive stroke is at least the actual gap. A larger margin costs motion time and consumes the travel reserve. In a separate test, a fixed signed offset represents placement error after a new final positive reversal even when the modeled play is cleared. The synthetic limits are 0 to 50,000 steps, 500 steps per command, 2,100 steps per run and 63 scan exposures. A route that fails its preflight triggers a refusal and the original return policy.

Image quality is the median of five paired effective-area ratios, reported as percent increase over the best focus at the midpoint of a hypothetical one-second exposure. For each pair, both sources use the same seeing and subpixel centers and are rendered independently from the model. Effective area is `(sum I)^2 / sum(I^2)`, which reports the equivalent number of uniformly illuminated pixels. The primary threshold is +5%. Refusals remain in the denominator. This diagnostic applies to isolated, noise-free source profiles. The elapsed costs use the original simulator's movement, command, settling and scan-capture times.

Replay reads the archived inputs and verifies the original optical renders, stages and costs before reporting the sensitivity. Run from the corresponding Achernar tree with the existing ML environment and a fresh results directory.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m ml.eval.bge.backlash_study ARCHIVE_DIR NEW_RESULTS_DIR
```

The archive directory contains `online.json`, `optical-receipt.json`, and the original `online-*` and `run-*` shards. `summary.json` records the input and source digests and aggregate counts. `landings.jsonl` contains each fixed decision, end state, terminal route, paired area, and timing.

## Combined-condition results

Counts are stellar starts with at most a 5% area increase. Each column has 392 starts. The timing column is the tracked policy's mean added terminal time relative to the original 25-step approach. The three numbers in the last column are additional refusals in the order of the three policy columns.

| Terminal gap | Preload | Post-reversal offset | Tracked early stop | Wide retry | Staged retry | Added terminal time | Additional refusals |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 20 | 0 | 0 | 56 | 106 | 65 | −0.364 s | 0 / 0 / 0 |
| 20 | 10 | 0 | 221 | 228 | 136 | −0.061 s | 0 / 0 / 0 |
| 20 | 25 | 0 | 369 | 310 | 236 | 0 | 0 / 0 / 0 |
| 40 | 25 | 0 | 123 | 160 | 103 | 0 | 0 / 0 / 0 |
| 40 | 45 | 0 | 362 | 309 | 237 | +0.080 s | 0 / 0 / 0 |
| 60 | 25 | 0 | 4 | 23 | 13 | 0 | 0 / 0 / 0 |
| 60 | 65 | 0 | 367 | 310 | 236 | +0.158 s | 0 / 0 / 0 |
| 60 | 65 | −5 | 337 | 259 | 246 | +0.158 s | 0 / 0 / 0 |
| 60 | 65 | +5 | 319 | 296 | 187 | +0.158 s | 0 / 0 / 0 |
| 60 | 65 | −15 | 151 | 111 | 150 | +0.158 s | 0 / 0 / 0 |
| 60 | 65 | +15 | 121 | 164 | 102 | +0.158 s | 0 / 0 / 0 |
| 60 | 250 | 0 | 340 | 167 | 164 | +0.776 s | 35 / 184 / 94 |

The 65-step approach cleared a 60-step terminal gap on every accepted landing. All 379 tracked landings were within 25 steps after a further +5-step placement error, while 319 met the optical threshold. The staged policy still declined 72 of 392 starts and missed the optical threshold on 84 of its 320 landings at the 65-step preload. These outcomes came from fixed scan histories and cannot establish performance on new focuser hardware or a physical tolerance in motor steps.
