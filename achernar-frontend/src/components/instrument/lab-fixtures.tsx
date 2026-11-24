/*
 * Lab fixtures for the instrument kit (redesign plan 1.2 rule 9, D15, M2).
 *
 * Every component in every state, for the dev-only /__lab page, which renders
 * each entry in Graphite, Night and Daylight. All values are fixture data:
 * plausible for the R50 rig, made up, and never fetched. Nothing here makes a
 * network call; the live TimeSeries source is a local timer that runs only
 * while a chart is subscribed. Never import this file outside the Lab.
 * Data lives in lab-data.ts and stateful demos in lab-demos.tsx.
 */

import type { ReactNode } from "react";
import { Camera, Crosshair, Focus, OctagonX, Play, Square } from "lucide-react";
import { asMeasurement, fixed, formatDec, formatEstimatedProgress, formatRA, formatTimestamp } from "@/lib/format";
import { LEVEL_LABEL, QUALIFIERS, SEVERITIES, type StatusLevel } from "@/lib/status/vocabulary";
import type { CamParam } from "@/api/achernar";
import { Button } from "@/components/ui/button";
import { REASONS } from "@/lib/capabilities";
import { createRecord, reduce, type CommandRecord, type LifecycleEvent, type NewRecord } from "@/lib/commands/lifecycle";
import { PaneBoundary, WorkspaceBoundary } from "./Boundary";
import { CapabilityGate } from "./CapabilityGate";
import { CommandStatusChip } from "./CommandStatusChip";
import { ControlField } from "./ControlField";
import { KeyValueList } from "./KeyValueList";
import { hfrFixture, manySeriesFixture, T0 } from "./lab-data";
import { ExposureFieldDemo, GainFieldDemo, LabCommandButton, LiveChart, NeverLoads, RecoveringBoundary, Thrower } from "./lab-demos";
import { NumberField } from "./NumberField";
import { Pane } from "./Pane";
import { PlannedNotice } from "./PlannedNotice";
import { Readout } from "./Readout";
import { StatusChip } from "./StatusChip";
import { StatusGlyph } from "./StatusGlyph";
import { TimeSeries } from "./TimeSeries";
import { staticSource, type SeriesSpec } from "./timeSeriesModel";
import { Toolbar, type ToolbarItem } from "./Toolbar";

export interface LabFixture {
  /** Stable id, "<component>/<state>". */
  id: string;
  component: string;
  state: string;
  /** What the fixture shows, for the Lab caption. */
  note: string;
  /** Suggested frame width in px. Without one the fixture takes the column width. */
  width?: number;
  render: () => ReactNode;
}

const LEVELS: readonly StatusLevel[] = [...SEVERITIES, ...QUALIFIERS];

/* Plan 4.2 example labels, one per level. */
const CHIP_EXAMPLES: Readonly<Record<StatusLevel, { label: string; detail?: string; age?: number }>> = {
  off: { label: "Disconnected" },
  standby: { label: "Connected", detail: "idle" },
  normal: { label: "Receiving", detail: "29.1 fps" },
  active: { label: "Exposing", detail: formatEstimatedProgress(42, 120) },
  caution: { label: "Simulator" },
  serious: { label: "Rejected: camera_busy" },
  critical: { label: "Link lost during exposure", age: 42_000 },
  unknown: { label: "Unknown" },
  stale: { label: "Stale", age: 6_000 },
  unsupported: { label: "Not supported by this camera driver" },
  "not-configured": { label: "Not configured: Mount · Focuser · Filter wheel · Guider" },
};

const HFR_SERIES: SeriesSpec[] = [
  { id: "hfr", label: "HFR", slot: 1, unit: "px" },
  { id: "fwhm", label: "FWHM", slot: 2, unit: "px" },
];

const MANY_SERIES: SeriesSpec[] = [1, 2, 3, 4, 5, 6].map((slot) => ({
  id: `s${slot}`,
  label: `Series ${slot}`,
  slot: slot as SeriesSpec["slot"],
}));

const STATIC_HFR = staticSource(hfrFixture());
const STATIC_MANY = staticSource(manySeriesFixture());
const STATIC_EMPTY = staticSource([[T0, T0 + 60], [null, null]]);

const noop = () => {};

const TOOLBAR_ITEMS: ToolbarItem[] = [
  { id: "live", label: "Live view", icon: <Play aria-hidden="true" />, onSelect: noop, pressed: true },
  { id: "capture", label: "Capture", icon: <Camera aria-hidden="true" />, onSelect: noop },
  { id: "focus", label: "Focus", icon: <Focus aria-hidden="true" />, onSelect: noop },
  { id: "crosshair", label: "Crosshair", icon: <Crosshair aria-hidden="true" />, onSelect: noop, pressed: false },
  { id: "abort", label: "Abort exposure", icon: <Square aria-hidden="true" />, disabledReason: "This camera cannot interrupt an exposure" },
  { id: "stop", label: "Stop live view", icon: <OctagonX aria-hidden="true" />, onSelect: noop, pinned: true },
];

const CAMERA_ROWS = [
  { id: "driver", key: "Driver", value: "gphoto2 (fixture)" },
  { id: "model", key: "Model", value: "Canon EOS R50" },
  { id: "format", key: "Live view", value: "MJPEG 960×640" },
  { id: "time", key: "Last frame", value: formatTimestamp(T0 * 1000), hint: "Fixture timestamp" },
  { id: "ra", key: "RA (J2000)", value: <span className="font-mono">{formatRA(5.5755)}</span> },
  { id: "dec", key: "Dec (J2000)", value: <span className="font-mono">{formatDec(22.0144)}</span> },
];

const HFR = fixed(2);

/* Lifecycle records for the CommandStatusChip and ControlField fixtures (plan 4.5). */
const AT = T0 * 1000;
type LabEvent = DistributiveOmit<LifecycleEvent, "at"> & { after?: number };
type DistributiveOmit<T, K extends PropertyKey> = T extends unknown ? Omit<T, K> : never;

function labRecord(input: Omit<NewRecord, "id" | "at">, events: readonly LabEvent[] = []): CommandRecord {
  let record = reduce(createRecord({ id: `lab-${input.action}`, at: AT, ...input }), { type: "request", at: AT });
  for (const { after = 1000, ...event } of events) record = reduce(record, { ...event, at: AT + after } as LifecycleEvent);
  return record;
}

const accepted: LabEvent = { type: "outcome", classification: { state: "accepted", payload: {} } };
const ISO_WRITE = { action: "camera.set_parameter", target: "camera:iso", subject: "ISO 800" };
const CAPTURE = { action: "camera.capture", target: "camera" };

const CHIP_RECORDS: ReadonlyArray<{ state: string; note: string; record: CommandRecord }> = [
  { state: "requested", note: "Requested, with the static Working… timer.", record: labRecord(ISO_WRITE) },
  {
    state: "in progress (estimate)",
    note: "A capture still waiting for its bundle: the honest status estimate.",
    record: labRecord(CAPTURE, [{ type: "progress", progress: { label: "Exposing · est. 42 of 120 s", fraction: 0.35, estimate: true } }]),
  },
  {
    state: "verified",
    note: "Positive evidence: the readback matched.",
    record: labRecord(ISO_WRITE, [accepted, { type: "verdict", verdict: { kind: "verified", label: "Applied 800" } }]),
  },
  {
    state: "applied differently",
    note: "Caution: the camera applied something else.",
    record: labRecord(CAPTURE, [accepted, { type: "verdict", verdict: { kind: "applied-differently", label: "Applied 30 s (asked 45 s)" } }]),
  },
  {
    state: "not verifiable",
    note: "Standby: accepted, and nothing can confirm it.",
    record: labRecord({ action: "mount.slew", target: "mount" }, [accepted, { type: "verdict", verdict: { kind: "not-verifiable", label: "Accepted · no readback" } }]),
  },
  {
    state: "verify timeout",
    note: "Caution: no evidence within the verifier's window.",
    record: labRecord({ action: "camera.stop_stream", target: "camera" }, [accepted, { type: "verdict", verdict: { kind: "timeout", label: "Accepted, not confirmed after 5 s" } }]),
  },
  {
    state: "rejected",
    note: "The code verbatim, the plain-language line, then the daemon's text.",
    record: labRecord(ISO_WRITE, [{
      type: "outcome",
      classification: {
        state: "rejected",
        error: { code: "camera_busy", message: "camera is busy with a capture (fixture)", plain: "Camera busy with another operation", status: 409, transport: "direct" },
      },
    }]),
  },
  {
    state: "not sent",
    note: "Nothing reached a daemon.",
    record: labRecord(CAPTURE, [{
      type: "outcome",
      classification: {
        state: "not-sent",
        reason: "no-daemon",
        error: { code: null, message: "No connected daemon is available for relay commands.", plain: null, status: 503, transport: "relay" },
      },
    }]),
  },
  {
    state: "indeterminate",
    note: "May have run: the relay's wait ended first.",
    record: labRecord({ action: "equipment.connect", target: "camera", lateVerifiable: true }, [{
      type: "outcome",
      after: 15_000,
      classification: {
        state: "indeterminate",
        reason: "relay-pending",
        error: { code: null, message: "The relay's wait ended before the daemon reported a result.", plain: null, status: 202, transport: "relay" },
      },
    }]),
  },
  {
    state: "verified · late",
    note: "The effect appeared in /status after an Indeterminate outcome.",
    record: labRecord({ action: "equipment.connect", target: "camera", lateVerifiable: true }, [
      {
        type: "outcome",
        classification: {
          state: "indeterminate",
          reason: "relay-lost-reply",
          error: { code: null, message: "Local daemon is not reachable from Django.", plain: null, status: 503, transport: "relay" },
        },
      },
      { type: "late-verified", after: 9000, label: "Verified · late · Connected" },
    ]),
  },
  { state: "aborted", note: "The operator's Stop ended it.", record: labRecord({ action: "focuser.move_relative", target: "focuser" }, [{ type: "abort" }]) },
];

function labControl(overrides: Partial<CamParam> & Pick<CamParam, "name">): CamParam {
  return { kind: "number", read_only: false, min: 0, max: 1000, step: 1, default: 0, current: 0, choices: [], ...overrides };
}

const ISO_CONTROL = labControl({ name: "iso", label: "ISO", kind: "selection", choices: ["Auto", "100", "200", "400", "800", "1600", "Unknown value 0x0042"], current: 4, group: "acquisition" });
const GAIN_CONTROL = labControl({ name: "gain", label: "Gain", current: 248, max: 500, group: "acquisition" });

export const labFixtures: readonly LabFixture[] = [
  // StatusGlyph: every level, always next to its label.
  ...LEVELS.map((level): LabFixture => ({
    id: `status-glyph/${level}`,
    component: "StatusGlyph",
    state: level,
    note: `${LEVEL_LABEL[level]} glyph at 12 and 16 px. Decorative: the label carries the meaning.`,
    render: () => (
      <span className="inline-flex items-center gap-2 text-sm text-fg">
        <StatusGlyph level={level} />
        <StatusGlyph level={level} size={16} />
        {LEVEL_LABEL[level]}
      </span>
    ),
  })),

  // StatusChip: every level inline, then the variants.
  ...LEVELS.map((level): LabFixture => ({
    id: `status-chip/inline-${level}`,
    component: "StatusChip",
    state: `inline · ${level}`,
    note: "Inline chip, 20 px, plan 4.2 example label.",
    render: () => <StatusChip level={level} {...CHIP_EXAMPLES[level]} />,
  })),
  {
    id: "status-chip/inline-md",
    component: "StatusChip",
    state: "inline · md (header)",
    note: "24 px header size, with an age from since/now.",
    render: () => <StatusChip level="normal" label="Live" detail="Direct" since={T0 * 1000 - 400} now={T0 * 1000} size="md" />,
  },
  {
    id: "status-chip/outline",
    component: "StatusChip",
    state: "outline",
    note: "Outlined tag, as for SHADOW models.",
    render: () => <StatusChip level="standby" label="Ready (shadow)" variant="outline" />,
  },
  ...(["caution", "serious", "critical", "stale"] as const).map((level): LabFixture => ({
    id: `status-chip/banner-${level}`,
    component: "StatusChip",
    state: `banner · ${level}`,
    note: "Tint and 2 px bar; outlined in Night, inverse video for Critical in Night.",
    width: 480,
    render: () => <StatusChip level={level} variant="banner" size="md" {...CHIP_EXAMPLES[level]} />,
  })),
  {
    id: "status-chip/clickable",
    component: "StatusChip",
    state: "clickable",
    note: "A chip with onClick renders a button with the focus outline.",
    render: () => <StatusChip level="caution" label="Stale" age={6_000} onClick={noop} />,
  },

  // Readout: every plan 4.8 state.
  {
    id: "readout/live",
    component: "Readout",
    state: "live",
    note: "Mono, tabular, right-aligned; unit in fg-secondary; method · n · age.",
    width: 200,
    render: () => <Readout label="HFR" value={2.84} unit="px" format={HFR} state="live" method="classical" n="38 stars" age={600} />,
  },
  {
    id: "readout/live-lg",
    component: "Readout",
    state: "live · lg, negative",
    note: "text-readout size; U+2212 minus; °C spaced.",
    width: 200,
    render: () => <Readout label="Sensor" value={-12.4} unit="°C" format={fixed(1)} state="live" age={1_200} size="lg" />,
  },
  {
    id: "readout/live-xl",
    component: "Readout",
    state: "live · xl, grouped",
    note: "text-readout-lg; five digits or more get thin-space groups (U+00A0 in mono).",
    width: 240,
    render: () => <Readout label="Focuser" value={12450} unit="steps" format={fixed(0)} state="live" age={300} size="xl" />,
  },
  {
    id: "readout/live-arcsec",
    component: "Readout",
    state: "live · unspaced unit",
    note: "″ takes no space (NIST).",
    width: 200,
    render: () => <Readout label="FWHM" value={3.12} unit="″" format={HFR} state="live" method="classical" n={38} age={600} />,
  },
  {
    id: "readout/stale",
    component: "Readout",
    state: "stale",
    note: "— in the value slot, Stale chip, last value dash-underlined in meta.",
    width: 200,
    render: () => <Readout label="HFR" value={null} lastKnown={2.41} unit="px" format={HFR} state="stale" age={6_000} />,
  },
  {
    id: "readout/unknown",
    component: "Readout",
    state: "unknown",
    note: "— with aria-label=\"no data\".",
    width: 200,
    render: () => <Readout label="HFR" value={null} unit="px" format={HFR} state="unknown" />,
  },
  {
    id: "readout/placeholder-zero",
    component: "Readout",
    state: "live, placeholder 0",
    note: "A daemon placeholder 0 without evidence becomes null and renders —, never 0.",
    width: 200,
    render: () => <Readout label="Stars" value={asMeasurement(0, false)} format={fixed(0)} state="live" />,
  },
  {
    id: "readout/unavailable",
    component: "Readout",
    state: "unavailable",
    note: "The R50 preview case: Analysis unavailable with the daemon's reason.",
    width: 240,
    render: () => (
      <Readout label="HFR" value={null} unit="px" format={HFR} state="unavailable" reason="preview JPEG is not measured" />
    ),
  },
  {
    id: "readout/unsupported",
    component: "Readout",
    state: "unsupported",
    note: "Written reason in fg-tertiary, never a dash alone.",
    width: 240,
    render: () => (
      <Readout label="Sensor" value={null} unit="°C" format={fixed(1)} state="unsupported" reason="Not supported by this camera driver" />
    ),
  },
  {
    id: "readout/estimate",
    component: "Readout",
    state: "estimate",
    note: "est. tag and a hatched progress bar (wall-clock estimate).",
    width: 220,
    render: () => (
      <Readout label="Elapsed" value={42} unit="s" format={fixed(0)} state="estimate" method="wall clock" progress={{ value: 42, max: 120 }} />
    ),
  },
  {
    id: "readout/sm",
    component: "Readout",
    state: "live · sm",
    note: "Dense size.",
    width: 160,
    render: () => <Readout label="Gain" value={800} format={fixed(0)} state="live" size="sm" />,
  },

  // KeyValueList
  {
    id: "key-value-list/regular",
    component: "KeyValueList",
    state: "regular, two columns",
    note: "28 px rows with hairlines; two columns at 360 px or wider.",
    width: 400,
    render: () => <KeyValueList rows={CAMERA_ROWS} aria-label="Camera" />,
  },
  {
    id: "key-value-list/dense",
    component: "KeyValueList",
    state: "dense",
    note: "24 px rows.",
    width: 400,
    render: () => <KeyValueList rows={CAMERA_ROWS.slice(0, 3)} dense />,
  },
  {
    id: "key-value-list/narrow",
    component: "KeyValueList",
    state: "narrow, stacked",
    note: "Below 360 px the value stacks under its key.",
    width: 300,
    render: () => <KeyValueList rows={CAMERA_ROWS} />,
  },

  // Pane / PanelHeader
  {
    id: "pane/plain",
    component: "Pane",
    state: "plain",
    note: "surface-1, 28 px header, no radius, no shadow.",
    width: 400,
    render: () => (
      <Pane title="Camera">
        <KeyValueList rows={CAMERA_ROWS.slice(0, 3)} />
      </Pane>
    ),
  },
  {
    id: "pane/actions",
    component: "Pane",
    state: "with actions",
    note: "Header actions on the end.",
    width: 400,
    render: () => (
      <Pane title="Quality" actions={<StatusChip level="unknown" label="Analysis unavailable" />}>
        <div className="grid grid-cols-2 gap-3 p-2">
          <Readout label="HFR" value={null} unit="px" format={HFR} state="unavailable" reason="preview JPEG is not measured" />
          <Readout label="Stars" value={null} format={fixed(0)} state="unknown" />
        </div>
      </Pane>
    ),
  },
  {
    id: "pane/collapsible",
    component: "Pane",
    state: "collapsible, open",
    note: "The title is a disclosure button.",
    width: 400,
    render: () => (
      <Pane title="Advanced" collapsible>
        <KeyValueList rows={CAMERA_ROWS.slice(3)} />
      </Pane>
    ),
  },
  {
    id: "pane/collapsed",
    component: "Pane",
    state: "collapsible, collapsed",
    note: "Collapse is instant: no transform motion.",
    width: 400,
    render: () => (
      <Pane title="Advanced" collapsible defaultCollapsed>
        <KeyValueList rows={CAMERA_ROWS.slice(3)} />
      </Pane>
    ),
  },

  // Toolbar
  {
    id: "toolbar/wide",
    component: "Toolbar",
    state: "everything fits",
    note: "36 px; a pressed toggle; a disabled item with its reason.",
    width: 900,
    render: () => <Toolbar label="Observe tools" items={TOOLBAR_ITEMS} />,
  },
  {
    id: "toolbar/overflow",
    component: "Toolbar",
    state: "overflowing",
    note: "Items move into More from the end; Stop live view is pinned.",
    width: 360,
    render: () => <Toolbar label="Observe tools" items={TOOLBAR_ITEMS} />,
  },
  {
    id: "toolbar/leading-trailing",
    component: "Toolbar",
    state: "leading and trailing",
    note: "Free content that never overflows.",
    width: 520,
    render: () => (
      <Toolbar
        label="Viewer tools"
        leading={<StatusChip level="normal" label="Receiving" detail="29.1 fps" />}
        items={TOOLBAR_ITEMS.slice(1, 4)}
        trailing={<StatusChip level="caution" label="Simulator" variant="outline" />}
      />
    ),
  },

  // NumberField
  {
    id: "number-field/readback",
    component: "NumberField",
    state: "draft and readback",
    note: "Commit with Enter, blur or Apply; shows the request until the fixture readback (clamped to 30 s) arrives.",
    width: 320,
    render: () => <ExposureFieldDemo />,
  },
  {
    id: "number-field/integer",
    component: "NumberField",
    state: "integer, range",
    note: "Type 60000 to see the inline range error. Arrow keys step by 100.",
    width: 320,
    render: () => <GainFieldDemo />,
  },
  {
    id: "number-field/unknown",
    component: "NumberField",
    state: "unknown value",
    note: "No readback yet: the placeholder is —.",
    width: 320,
    render: () => <NumberField label="Exposure" value={null} unit="s" min={0} max={600} precision={1} onCommit={noop} />,
  },
  {
    id: "number-field/disabled",
    component: "NumberField",
    state: "disabled with reason",
    note: "fg-disabled, reason as visible text.",
    width: 320,
    render: () => (
      <NumberField label="Cooler set point" value={null} unit="°C" precision={1} onCommit={noop} disabledReason="Not supported by this camera driver" />
    ),
  },

  // PlannedNotice
  {
    id: "planned-notice/default",
    component: "PlannedNotice",
    state: "default",
    note: "circle-dashed glyph, fg-tertiary, nothing to click.",
    width: 400,
    render: () => <PlannedNotice feature="Plan Tonight" requires="the offline ephemeris (M10)" />,
  },

  // TimeSeries
  {
    id: "time-series/static-gaps",
    component: "TimeSeries",
    state: "static, null gap",
    note: "10 min at 1 Hz with a 40 s dropout drawn as a gap, not a joined line.",
    width: 640,
    render: () => <TimeSeries source={STATIC_HFR} series={HFR_SERIES} label="HFR and FWHM, fixture, 10 min" zone="utc" />,
  },
  {
    id: "time-series/live",
    component: "TimeSeries",
    state: "live, throttled",
    note: "A 20 Hz fixture feed redrawn at 4 Hz or less; paused while hidden.",
    width: 640,
    render: () => <LiveChart />,
  },
  {
    id: "time-series/many",
    component: "TimeSeries",
    state: "six series",
    note: "Night keeps four (dash patterns) and says so.",
    width: 640,
    render: () => <TimeSeries source={STATIC_MANY} series={MANY_SERIES} label="Six fixture series" zone="utc" />,
  },
  {
    id: "time-series/empty",
    component: "TimeSeries",
    state: "empty",
    note: "All-null data: No data in this window.",
    width: 640,
    render: () => <TimeSeries source={STATIC_EMPTY} series={[{ id: "hfr", label: "HFR", slot: 1 }]} label="HFR, no data" zone="utc" height={120} />,
  },

  // Boundaries
  {
    id: "pane-boundary/error",
    component: "PaneBoundary",
    state: "error, recovers",
    note: "A child threw; Reload pane remounts it (this fixture then renders).",
    width: 400,
    render: () => <RecoveringBoundary />,
  },
  {
    id: "pane-boundary/loading",
    component: "PaneBoundary",
    state: "suspended",
    note: "Static Loading text: no spinner, no skeleton.",
    width: 400,
    render: () => (
      <PaneBoundary name="Trends">
        <NeverLoads />
      </PaneBoundary>
    ),
  },
  {
    id: "workspace-boundary/error",
    component: "WorkspaceBoundary",
    state: "error",
    note: "Fills the workspace area; Reload workspace (this fixture throws again).",
    width: 640,
    render: () => (
      <WorkspaceBoundary name="Observe">
        <Thrower />
      </WorkspaceBoundary>
    ),
  },

  // CapabilityGate (M4)
  {
    id: "capability-gate/enabled",
    component: "CapabilityGate",
    state: "enabled",
    note: "The capability holds: the control as it is.",
    width: 280,
    render: () => <CapabilityGate requires={{ ok: true }}><Button>Start live view</Button></CapabilityGate>,
  },
  {
    id: "capability-gate/disabled",
    component: "CapabilityGate",
    state: "disabled with a reason",
    note: "fg-disabled, the reason as visible text under it (never a tooltip).",
    width: 280,
    render: () => (
      <CapabilityGate requires={{ ok: false, reason: REASONS.reconnectRequired }}>
        <Button>Start live view</Button>
      </CapabilityGate>
    ),
  },
  {
    id: "capability-gate/abort-exposure",
    component: "CapabilityGate",
    state: "disabled, with an estimate",
    note: "Abort exposure stays visible until a driver supports it (plan 6.1.5).",
    width: 280,
    render: () => (
      <CapabilityGate requires={{ ok: false, reason: "Not supported by this camera driver. The exposure ends in about 1 min 18 s." }}>
        <Button variant="outline">Abort exposure</Button>
      </CapabilityGate>
    ),
  },

  // CommandStatusChip (M4): every lifecycle state, at a fixed clock.
  ...CHIP_RECORDS.map(({ state, note, record }): LabFixture => ({
    id: `command-status-chip/${state.replace(/[^a-z]+/g, "-")}`,
    component: "CommandStatusChip",
    state,
    note,
    width: 320,
    render: () => <CommandStatusChip record={record} now={AT + 12_000} />,
  })),

  // CommandButton (M4): fixture sends only; nothing leaves the page.
  {
    id: "command-button/disabled",
    component: "CommandButton",
    state: "disabled with a reason",
    note: "Availability from a capability predicate.",
    width: 280,
    render: () => <CapabilityGate requires={{ ok: false, reason: REASONS.noLink }}><Button>Capture</Button></CapabilityGate>,
  },
  {
    id: "command-button/answers",
    component: "CommandButton",
    state: "runs, then verified",
    note: "Working… 00:01 while the fixture answers after 1.5 s; then the verdict. The theme columns share one record, as two controls for one action do.",
    width: 280,
    render: () => <LabCommandButton behaviour="answers" label="Run (answers)" />,
  },
  {
    id: "command-button/refuses",
    component: "CommandButton",
    state: "rejected",
    note: "A 409 camera_busy: code, plain line, the daemon's text.",
    width: 280,
    render: () => <LabCommandButton behaviour="refuses" label="Run (refused)" />,
  },
  {
    id: "command-button/no-reply",
    component: "CommandButton",
    state: "indeterminate, then confirm",
    note: "No reply: Indeterminate. Pressing again within 120 s asks first.",
    width: 280,
    render: () => <LabCommandButton behaviour="no-reply" label="Run (no reply)" />,
  },

  // ControlField (M4): one per editor, with lifecycle chips.
  {
    id: "control-field/selection",
    component: "ControlField",
    state: "selection",
    note: "Radix Select (in-page in Night); index submitted, label shown; unknown values not choosable.",
    width: 320,
    render: () => <ControlField param={ISO_CONTROL} onCommit={noop} />,
  },
  {
    id: "control-field/selection-requested",
    component: "ControlField",
    state: "selection, requested",
    note: "The field keeps the readback; the chip says what was asked.",
    width: 320,
    render: () => <ControlField param={ISO_CONTROL} onCommit={noop} record={labRecord(ISO_WRITE)} disabledReason={REASONS.duplicate} />,
  },
  {
    id: "control-field/number-applied-differently",
    component: "ControlField",
    state: "number, applied differently",
    note: "NumberField with explicit Apply; readback 248 against a request of 250.",
    width: 320,
    render: () => (
      <ControlField
        param={GAIN_CONTROL}
        onCommit={noop}
        record={labRecord({ action: "camera.set_parameter", target: "camera:gain", subject: "Gain 250" }, [
          accepted,
          { type: "verdict", verdict: { kind: "applied-differently", label: "Applied 248 (asked 250)" } },
        ])}
      />
    ),
  },
  {
    id: "control-field/bool",
    component: "ControlField",
    state: "bool",
    note: "Switch with its state in words.",
    width: 320,
    render: () => <ControlField param={labControl({ name: "cooler_on", label: "Cooler", kind: "bool", max: 1, current: 1 })} onCommit={noop} />,
  },
  {
    id: "control-field/disabled",
    component: "ControlField",
    state: "disabled with a reason",
    note: "Never during an exposure (409 camera_busy).",
    width: 320,
    render: () => <ControlField param={GAIN_CONTROL} onCommit={noop} disabledReason={REASONS.exposing} />,
  },
  {
    id: "control-field/read-only",
    component: "ControlField",
    state: "read-only",
    note: "The value and a read-only tag; no editor.",
    width: 320,
    render: () => (
      <ControlField param={labControl({ name: "temperature", label: "Sensor temperature", kind: "celsius", unit: "°C", read_only: true, step: 0.1, current: -9.8 })} onCommit={noop} />
    ),
  },
];
