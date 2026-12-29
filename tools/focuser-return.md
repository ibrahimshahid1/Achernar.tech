# Compare loaded focuser returns

Measure how consistently the installed drawtube returns to one controller target after a probe sweep and re-seat. The worksheet compares a fresh direct landing with a separate probe-and-return attempt at the same target. It also measures the change from the probe attempt’s own pre-reversal reading. This is the physical quantity varied in the [synthetic seating sensitivity study](../ml/eval/bge/return_repeatability.md).

## Record the trials

Use Python 3.11 or newer. Start a new worksheet from the repository root.

```sh
python3 tools/focuser_return.py init ~/focuser-return-session
```

Fill `manifest.json` and `returns.csv`. Record the installed rig, device, settings snapshot or digest as `configuration_id`, compensation owner, one fixed `target_steps`, and settle interval in seconds. Use `source` of `measured` for physical observations or `demonstration` for a dry run. Mount the independent instrument at the drawtube or camera carriage. Describe its mounting and datum in `instrument`. Enter signed micrometres with outward displacement positive and keep one instrument zero within each load and direction group. Include resolution, alignment, fixture flex and zero drift in the bound `reading_error_um` for each reading.

Use the operating envelope, stop method, preload, and travel accounting in the [installed-rig calibration procedure](focuser-calibration.md). An authorized operator determines which routes are feasible. Keep the full camera and cable load, tracking state, hold settings, and compensation fixed within each group. Record distinct loaded orientations as separate cases, including the worst expected gravity or cable loading. Test directions separately where feasible. `direction` names the final physical approach toward the target and must also match the loaded approach through the probe center. The same logical target and actual readback are required for every recorded landing and probe center. Use separate worksheets for different controller targets or configurations.

Make at least three pairs per sampled load and direction. For each pair, start both arms independently from matched setup and loading. Alternate which arm runs first across pairs and match the starting history and elapsed interval to the final reading as closely as practical. Keep both final readings close in time. Use the same settled measurement procedure at the probe center and the two landings.

- `direct` takes the ordinary loaded approach to the target. Leave the last three CSV fields blank.
- `reseat` passes through the target on the loaded probe approach. Record the settled probe-center timestamp, controller readback and independent drawtube reading in the last three fields. Complete the planned sweep, leave the target, re-establish the declared preload, and return to the same target. Record the independent final landing in `landed_um`.

Use one chronological row per attempt and the same `case`, `direction` and `pair` for its two arms. Give each attempt a distinct `trace_id` that locates its original time and motion record. Use ISO 8601 timestamps with a UTC offset. Preserve the actual controller moves and readbacks, physical approach direction and loading, temperatures, delays and any instrument-zero checks in the trace. Log failed attempts separately with their reasons and counts, including arrival mismatches, binding, loss of origin, unexpected movement and changing loads. For a completed pair with an invalid arm, reacquire both arms under verified conditions and use a fresh pair ID. Retain the failed traces and include their counts when reviewing repeatability.

```sh
python3 tools/focuser_return.py summarize ~/focuser-return-session
python3 tools/focuser_return.py summarize ~/focuser-return-session \
  --calibration ~/focuser-calibration-review.json \
  --output ~/focuser-return-session-summary.json
```

The first command reports micrometres. The optional calibration receipt adds outward-positive equivalent steps, which are signed displacements and can be fractional. Supply a v3 receipt from `focuser_calibration.py verify` or `verify --mechanical-only` with a measured scale covering the target and probe neighborhood under the same load and settings. The tool matches receipt source, rig, device, configuration, compensation owner, load case, orientation and load description. Confirm separately that the receipt’s local scale still applies to the sampled range and conditions.

## Read the comparison

- `reseat_minus_probe_center` is the change across the final re-seat within the same probe attempt. It includes any drift between those readings.
- `reseat_minus_direct` is the difference between the two independent routes in a pair. It includes both landings’ variability and any time or loading differences between them.
- `direct` and `reseat` report the sampled spread of their own landings. Their absolute positions use the instrument zero specified by the operator.

Each group reports sample standard deviation and peak-to-peak spread. The two signed contrasts also report the median, the greatest observed absolute difference, and every pair’s readings and difference. Each difference has a worst-case instrument allowance of twice the single-reading bound. The peak-to-peak bound for two differences allows four reading errors. In step units, bounds use the least and greatest quotients over the physical interval and positive calibration scale bounds. These are bounds on the recorded values under the declared measurement error, with sample standard deviation given as observed. With three pairs, the summaries describe the sampled attempts and give no estimate of rare failures. The result is a mechanical comparison. Optical benefit and eligibility for any supervised trial require separate evidence.

## Worked dry run

Create a fresh folder and save this as its `manifest.json`.

```json
{
  "schema": "achernar-focuser-return-v1",
  "source": "demonstration",
  "session_id": "demo-session",
  "rig_id": "demo-rig",
  "device_id": "demo-device",
  "configuration_id": "demo-settings",
  "compensation_owner": "off",
  "target_steps": 1000,
  "settle_s": 0.8,
  "instrument": "demonstration independent comparator",
  "reading_error_um": 0.5,
  "load_cases": [{"id": "low", "altitude_deg": 25, "load_description": "camera and supported cables"}]
}
```

Save these invented observations as `returns.csv`.

```csv
case,direction,pair,route,landed_at,reported_steps,landed_um,trace_id,probe_center_at,probe_center_reported_steps,probe_center_um
low,outward,1,direct,2026-12-29T00:00:10Z,1000,100,D1,,,
low,outward,1,reseat,2026-12-29T00:00:40Z,1000,102,R1,2026-12-29T00:00:30Z,1000,101
low,outward,2,reseat,2026-12-29T00:01:20Z,1000,103,R2,2026-12-29T00:01:10Z,1000,102
low,outward,2,direct,2026-12-29T00:01:40Z,1000,101,D2,,,
low,outward,3,direct,2026-12-29T00:02:00Z,1000,99,D3,,,
low,outward,3,reseat,2026-12-29T00:02:40Z,1000,97,R3,2026-12-29T00:02:30Z,1000,101
```

Run `python3 tools/focuser_return.py summarize <folder>`. The direct and re-seat landings span 2 and 6 µm, respectively. Re-seat minus direct is +2, +2 and −2 µm, with a median of +2 µm and a bounded interval from +1 to +3 µm. Re-seat minus probe-center is +1, +1 and −4 µm. The greatest absolute within-attempt change is 4 µm, with a bounded interval from 3 to 5 µm. With an illustrative calibration of 2.0 µm/step bounded by 1.9 and 2.1 µm/step, the last pair’s −4 µm change is −2.0 equivalent steps with bounds of approximately −2.63 to −1.43 equivalent steps.
