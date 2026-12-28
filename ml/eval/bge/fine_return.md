# Two-sided fine focus after a loaded return

The purpose is to improve the delivered stellar image when a coarse scan
stops near focus but the final approach has a position error. This study
keeps each old decision, including refusals. It compares optional probes
against going directly to the original command. All images and drive
trajectories in this experiment are synthetic.

## Decision and independent grade

Use the frozen 192-start terminal-reserve study with 60 steps of lost
motion, eight seeds, seven stellar fields, a blank field and three starting
offsets. Reconstruct the measured prefix from the command record. Check
the direct trajectory and original score before adding the following steps.

1. Preflight the complete route, including a 65-step positive preload,
   nine more readings, and enough travel to return on the positive flank
   for any result within 16 steps. Limits are 500 steps per command,
   2,100 total travel and 51 exposures including the original scan. A
   separate comparison allows 60. Keep the original decision if the
   extra work cannot fit.
2. Take three one-second exposures at each of x−16, x and x+16, with
   0.5 s readout per frame. Match at least three stable tracks across
   all three stations. Reject relative flux changes outside 0.65–1.35
   after correcting each flank for median throughput.
3. For each track divide each outer area by its center area. With L
   and R the median ratios, set B = (L + R)/2 − 1. The three-point
   quadratic has a vertex at 16(L − R)/(4B) steps relative to x.
   Require B ≥ 0.12, at least 75% directional agreement and a proposed
   move of at least two steps. Round and clip to the bracket. Otherwise
   return to x with the same preload. A control uses squared half-flux
   radius (HFR) in place of measured effective area.
4. Use an independent optical renderer to compare delivered and ideal
   noise-effective stellar area at the first science exposure midpoint.
   Require at most 5% excess area. Scene identity, physical residual
   and optical truth stay outside the decision.

## What the extra exposures buy

Each entry counts stellar starts out of 168. Nominal uses zero bias.
The ±5 column requires passing separately at −5, 0 and +5. The ±10
column also requires passing at −10 and +10. Intermediate biases were
not evaluated. These outcomes reuse fields and noise draws across methods.
All 24 blank starts still abstain.

| Stable position bias | Nominal | Through ±5 | Through ±10 |
| --- | ---: | ---: | ---: |
| Direct return | 152 | 114 | 70 |
| 51 exposures, probe then return to x | 153 | 110 | 67 |
| 51 exposures, squared HFR | 153 | 127 | 89 |
| 51 exposures, area | 153 | 130 | 93 |
| 60 exposures, squared HFR | 153 | 141 | 104 |
| 60 exposures, area | 153 | 144 | 108 |

At 51 exposures, 82 starts could probe, 73 ran out of exposure budget
and 13 had no original landing. The 60-exposure arm probed 139 starts,
with 16 limited by travel. Each extra probe sequence took about 15 s,
averaging 7.3 s per stellar attempt at the lower cap. The 51-frame
area decision gained 18 and lost two starts at ±5 relative to direct.
At ±10 it gained 30 and lost seven.

### Is the position error repeatable?

The direct approach experiences the original bias. After the local sweep
the loaded return might preserve that bias, remove it or reverse its sign.
The table gives the 51-frame results through ±5. The same-time control
evaluates the old command at the precise arrival time and final bias of
the correction. It separates timing from command choice.

| Bias after the final reversal | Direct | Probe, no change | Same-time control | Area correction |
| --- | ---: | ---: | ---: | ---: |
| Preserved | 114 | 110 | 109 | 130 |
| Removed | 114 | 134 | 132 | 124 |
| Sign reversed | 114 | 110 | 111 | 106 |

When the bias disappears, the correction beats direct but loses to both
probe controls. Extra motion alone can produce a better image. At zero
bias, even the stable-seat correction and the simulated probe route with
no adjustment tied at 153. The main gain depends on a repeatable error.

The [one-direction approach](monotone_return.md) avoids the final reversal.
The [seating sensitivity experiment](return_repeatability.md) perturbs
only the final return and tests every integer change within each radius.
Measure the installed rig's loaded repeatability and optical tolerance
with the [calibration procedure](../../../tools/focuser-calibration.md)
before considering any real control change. Simulated motor steps have
no universal physical scale.

## Reproduce

Run in the node01 BGE Python environment. The controlled reference is
`ibr80-fine-return-20261228T221401Z/controlled/first` on the node SSD.
The visit records include measured track support, decision diagnostics,
image hashes, command costs and paired optical outcomes.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
base=/scratch/achernar_ml_runs/achernar-bge-runs
run=$(python3 -m ml.run_storage bge ibr80-fine-$(date -u +%Y%m%dT%H%M%SZ))
python -m ml.eval.bge.fine_return_study \
  "$base/ibr80-reserve-validation-dec28/strict-results" "$run/fine"
```
