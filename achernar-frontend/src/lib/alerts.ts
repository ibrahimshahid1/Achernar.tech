/*
 * Client-side alerts (redesign plan 4.7).
 *
 * Three layers:
 *
 * 1. `deriveAlerts(inputs, now)` turns plain facts (booleans, timestamps,
 *    ages; no store or socket types) into the conditions of the 4.7 table.
 *    Each has a stable key, so deriving the same condition every second
 *    updates one alert instead of adding another.
 * 2. Pure reducers (`syncAlerts`, `acknowledgeAlert`, `shelveAlert`, ...)
 *    run the lifecycle: Active-unacknowledged → Active-acknowledged →
 *    Cleared-unacknowledged → Cleared, plus shelving (ISA-18.2) and the flood
 *    summary (EEMUA). Every function takes `now`; none reads a clock.
 * 3. A thin zustand store (`createAlertStore(clock)`) that binds them to an
 *    injected clock.
 *
 * Condition alerts clear when their condition is no longer derived. Event
 * alerts (a rejected or indeterminate command, capture warnings) are latched:
 * there is no condition to clear, so they stay until acknowledged. When a
 * source's facts are unknown (no fresh status, say) its alerts hold their
 * state: an alarm returns to normal only when normal is observed.
 */

import { create } from "zustand";
import type { CameraDescriptor } from "../api/achernar";
import type { EquipmentState } from "../types/achernar";
import { SEVERITY_RANK, type Severity } from "./status/vocabulary";

// ── Vocabulary ───────────────────────────────────────────────────────────

/** Alerts start at Caution: nothing below it is a problem (plan 4.2). */
export type AlertSeverity = Extract<Severity, "caution" | "serious" | "critical">;

export type AlertSource = "link" | "device" | "camera" | "preview" | "measurement" | "command" | "capture" | "clock";

export type AlertActionId = "reconnect-camera" | "open-equipment" | "open-diagnostics";

export interface AlertAction {
  id: AlertActionId;
  label: string;
}

export interface AlertCondition {
  /** Stable while the condition holds. A different occurrence gets a different key or a new raise. */
  key: string;
  severity: AlertSeverity;
  source: AlertSource;
  title: string;
  /** When the condition began. An ongoing occurrence keeps its first `since`. */
  since: number;
  evidence: string;
  action?: AlertAction;
  /** An event with no condition to clear: it stays until acknowledged. */
  latched?: boolean;
}

/** Thresholds from plan 4.6 and 4.7. Each condition needs "more than", so the boundary itself does not alert. */
export const LINK_LOST_AFTER_MS = 4_000;
export const NO_PREVIEW_ALERT_AFTER_MS = 10_000;
export const MEASUREMENT_ALERT_AFTER_MS = 10_000;
export const CLOCK_SKEW_ALERT_MS = 1_000;
export const FLOOD_WINDOW_MS = 10 * 60_000;
/** More than this many raises inside the window is a flood. */
export const FLOOD_THRESHOLD = 10;

const RECONNECT: AlertAction = { id: "reconnect-camera", label: "Reconnect" };
const OPEN_EQUIPMENT: AlertAction = { id: "open-equipment", label: "Open Equipment" };
const OPEN_DIAGNOSTICS: AlertAction = { id: "open-diagnostics", label: "Open Diagnostics" };

// ── Inputs ───────────────────────────────────────────────────────────────
//
// Each group is optional. `null` or `undefined` means "unknown right now":
// that source's alerts hold their state. Pass an explicit value (for example
// `{ reachable: false }`) to let a condition clear.

/** What makes a loss Critical (plan 4.2 rule 4). */
export type ActivityInProgress = "exposure" | "motion" | "run";

export interface LinkFacts {
  /** A fresh status arrived at least once in this page session ("Was Live"). */
  everLive: boolean;
  /** When the last fresh status arrived. */
  lastFreshAt: number | null;
  /** What the last fresh status showed in progress (see `activityInProgress`). */
  activityAtLastFresh: ActivityInProgress | null;
}

export interface DeviceFacts {
  /** The `device_health` key: "mount", "focuser", ... */
  kind: string;
  /** Display name: "Mount", "Focuser". */
  label: string;
  /** Connected at some point in this page session. */
  connectedThisSession: boolean;
  /** `device_health[kind]` reports disconnected. */
  disconnected: boolean;
  lastError: string | null;
  /** `last_checked_at`, in ms. */
  lastCheckedAt: number | null;
  /** What it was doing when last seen connected ("moving", "exposing"); non-null makes the loss Critical. */
  activityWhenLost: string | null;
}

export interface CameraAlertFacts {
  activity: CameraDescriptor["activity"] | null;
  connectionId: string | null;
  lastError: string | null;
  /** The last `409 camera_reconnect_required`, which holds until a new connection id appears. */
  reconnectRejection?: { connectionId: string; at: number; message?: string | null } | null;
}

export interface PreviewFacts {
  /** The daemon's streaming flag. */
  liveViewOn: boolean;
  /** When this page began waiting for frames: live view seen on, or a viewer subscribed, whichever is later. */
  waitingSince: number | null;
  lastFreshFrameAt: number | null;
}

export interface MeasurementFacts {
  liveViewOn: boolean;
  /** The telemetry socket is reachable from this page (plan 4.6). */
  reachable: boolean;
  waitingSince: number | null;
  /** The last observation of any status. `AnalysisUnavailable` counts: on preview formats it is permanent. */
  lastObservationAt: number | null;
}

export interface CommandOutcomeFacts {
  /** The lifecycle record id: one alert per record. */
  id: string;
  action: string;
  /** Plain-language name, for example "Start live view". Defaults to the action. */
  label?: string;
  outcome: "rejected" | "indeterminate";
  /** When the record reached this state. */
  at: number;
  /** The code, message or relay text, verbatim. */
  detail?: string | null;
}

export interface CaptureWarningFacts {
  captureId: string;
  at: number;
  /** `CaptureResult.metadata.warnings`. */
  warnings: readonly string[];
}

export interface ClockFacts {
  /** Running median of `receivedAt − sourceTimestamp` (plan 4.6). */
  medianOffsetMs: number | null;
}

export interface SuppressionFacts {
  /** Device classes and whether this rig has one configured. `false` quiets that class with a reason. */
  configured?: Readonly<Record<string, boolean>>;
  /** Why measurements are unreachable from this page, when they are. */
  measurementsUnavailable?: string | null;
}

export interface AlertInputs {
  link: LinkFacts;
  devices?: readonly DeviceFacts[] | null;
  camera?: CameraAlertFacts | null;
  preview?: PreviewFacts | null;
  measurements?: MeasurementFacts | null;
  commands?: readonly CommandOutcomeFacts[] | null;
  captures?: readonly CaptureWarningFacts[] | null;
  clock?: ClockFacts | null;
  suppression?: SuppressionFacts | null;
}

/** A class of alerts that is quiet on purpose, with the reason (plan 4.7). */
export interface SuppressedClass {
  class: string;
  text: string;
}

// ── Derivation ───────────────────────────────────────────────────────────

/**
 * What the status shows in progress, for `LinkFacts.activityAtLastFresh`.
 * An exposure outranks motion, which outranks a run, only for the title.
 */
export function activityInProgress(status: EquipmentState | undefined): ActivityInProgress | null {
  if (!status) return null;
  const camera = status.camera;
  const busy = status.busy;
  if (camera?.exposing === true || camera?.status === "exposing" || camera?.status === "downloading" || busy?.exposing === true) {
    return "exposure";
  }
  if (status.focuser?.moving === true || status.mount?.slewing === true || status.filter_wheel?.moving === true
    || busy?.slewing === true || busy?.parking === true || busy?.flipping === true || busy?.centering === true
    || busy?.filter_changing === true) {
    return "motion";
  }
  if (busy?.autofocus === true) return "run";
  return null;
}

const ACTIVITY_PHRASE: Readonly<Record<ActivityInProgress, string>> = {
  exposure: "during exposure",
  motion: "during motion",
  run: "during a run",
};

/** Milliseconds past the threshold, or null when the condition does not hold. */
function overdue(now: number, reference: number | null, thresholdMs: number): number | null {
  if (reference === null) return null;
  return now - reference > thresholdMs ? reference + thresholdMs : null;
}

function latest(...times: Array<number | null | undefined>): number | null {
  let best: number | null = null;
  for (const time of times) if (typeof time === "number" && Number.isFinite(time) && (best === null || time > best)) best = time;
  return best;
}

function linkAlert(link: LinkFacts, now: number): AlertCondition | null {
  if (!link.everLive) return null; // never reached: "Not connected", an Off state, not an alert
  const since = overdue(now, link.lastFreshAt, LINK_LOST_AFTER_MS);
  if (since === null) return null;
  const active = link.activityAtLastFresh;
  return {
    key: "link.lost",
    severity: active ? "critical" : "serious",
    source: "link",
    title: active ? `Link lost ${ACTIVITY_PHRASE[active]}` : "Link lost",
    since,
    evidence: `No successful status from the daemon for more than ${LINK_LOST_AFTER_MS / 1000} s.`,
  };
}

function deviceAlert(device: DeviceFacts, now: number): AlertCondition | null {
  const lastError = device.lastError?.trim();
  if (!device.connectedThisSession || !device.disconnected || !lastError) return null;
  const active = device.activityWhenLost;
  return {
    key: `device.lost:${device.kind}`,
    severity: active ? "critical" : "serious",
    source: "device",
    title: active ? `${device.label} lost while ${active}` : `${device.label} lost`,
    since: device.lastCheckedAt ?? now,
    evidence: `Lost: ${lastError}`,
    action: OPEN_EQUIPMENT,
  };
}

/**
 * Reconnect required supersedes Camera error: the same `error` activity
 * would otherwise raise both, and the reconnect alert carries the error text.
 */
function cameraAlerts(camera: CameraAlertFacts, now: number): AlertCondition[] {
  const rejection = camera.reconnectRejection;
  const rejected = rejection != null && camera.connectionId !== null && rejection.connectionId === camera.connectionId;
  if (camera.connectionId !== null && (camera.activity === "error" || rejected)) {
    return [{
      key: `camera.reconnect-required:${camera.connectionId}`,
      severity: "serious",
      source: "camera",
      title: "Stream state uncertain: reconnect required",
      since: rejected && camera.activity !== "error" ? rejection.at : now,
      evidence: camera.lastError ?? rejection?.message ?? "The daemon refuses live view and capture until the camera reconnects (camera_reconnect_required).",
      action: RECONNECT,
    }];
  }
  if (camera.activity === "error") {
    return [{
      key: "camera.error",
      severity: "serious",
      source: "camera",
      title: "Camera error",
      since: now,
      evidence: camera.lastError ?? "The camera reported an error without detail.",
      action: OPEN_EQUIPMENT,
    }];
  }
  return [];
}

function previewAlert(preview: PreviewFacts, now: number): AlertCondition | null {
  if (!preview.liveViewOn) return null;
  const since = overdue(now, latest(preview.waitingSince, preview.lastFreshFrameAt), NO_PREVIEW_ALERT_AFTER_MS);
  if (since === null) return null;
  return {
    key: "preview.no-frames",
    severity: "caution",
    source: "preview",
    title: "No preview frames",
    since,
    evidence: `Live view is on, but no fresh frame has arrived for more than ${NO_PREVIEW_ALERT_AFTER_MS / 1000} s.`,
  };
}

function measurementAlert(measurements: MeasurementFacts, now: number): AlertCondition | null {
  if (!measurements.liveViewOn || !measurements.reachable) return null;
  const since = overdue(now, latest(measurements.waitingSince, measurements.lastObservationAt), MEASUREMENT_ALERT_AFTER_MS);
  if (since === null) return null;
  return {
    key: "measurement.stale",
    severity: "caution",
    source: "measurement",
    title: "Measurement stale",
    since,
    evidence: `Live view is on and measurements are reachable, but no observation has arrived for more than ${MEASUREMENT_ALERT_AFTER_MS / 1000} s.`,
  };
}

function commandAlert(command: CommandOutcomeFacts): AlertCondition {
  const label = command.label ?? command.action;
  const rejected = command.outcome === "rejected";
  return {
    key: `command:${command.id}`,
    severity: rejected ? "serious" : "caution",
    source: "command",
    title: rejected ? `Rejected: ${label}` : `Indeterminate: ${label}`,
    since: command.at,
    evidence: command.detail
      ?? (rejected ? "The daemon refused the command." : "No result arrived. The command may still be running; watching device state."),
    latched: true,
  };
}

function captureAlert(capture: CaptureWarningFacts): AlertCondition | null {
  const warnings = capture.warnings.filter((warning) => warning.trim().length > 0);
  if (warnings.length === 0) return null;
  return {
    key: `capture.warnings:${capture.captureId}`,
    severity: "caution",
    source: "capture",
    title: warnings.length === 1 ? "Capture warning" : `Capture warnings (${warnings.length})`,
    since: capture.at,
    evidence: warnings.join("; "),
    latched: true,
  };
}

function clockAlert(clock: ClockFacts, now: number): AlertCondition | null {
  const offset = clock.medianOffsetMs;
  if (offset === null || !Number.isFinite(offset) || Math.abs(offset) <= CLOCK_SKEW_ALERT_MS) return null;
  return {
    key: "clock.skew",
    severity: "caution",
    source: "clock",
    title: "Clock skew",
    since: now,
    evidence: `Frames are arriving, but their timestamps are ${(Math.abs(offset) / 1000).toFixed(1)} s off this device's clock. Check time sync.`,
    action: OPEN_DIAGNOSTICS,
  };
}

/** The conditions of the 4.7 alert table that hold at `now`. */
export function deriveAlerts(inputs: AlertInputs, now: number): AlertCondition[] {
  const out: AlertCondition[] = [];
  const push = (condition: AlertCondition | null) => { if (condition) out.push(condition); };
  push(linkAlert(inputs.link, now));
  for (const device of inputs.devices ?? []) push(deviceAlert(device, now));
  if (inputs.camera) out.push(...cameraAlerts(inputs.camera, now));
  if (inputs.preview) push(previewAlert(inputs.preview, now));
  if (inputs.measurements) push(measurementAlert(inputs.measurements, now));
  for (const command of inputs.commands ?? []) push(commandAlert(command));
  for (const capture of inputs.captures ?? []) push(captureAlert(capture));
  if (inputs.clock) push(clockAlert(inputs.clock, now));
  return out;
}

/** Sources whose facts are unknown in `inputs`: their alerts hold their state. */
export function heldSources(inputs: AlertInputs): AlertSource[] {
  const held: AlertSource[] = [];
  if (inputs.devices == null) held.push("device");
  if (inputs.camera == null) held.push("camera");
  if (inputs.preview == null) held.push("preview");
  if (inputs.measurements == null) held.push("measurement");
  if (inputs.clock == null) held.push("clock");
  return held;
}

const CLASS_LABEL: Readonly<Record<string, string>> = {
  camera: "Camera",
  mount: "Mount",
  focuser: "Focuser",
  filter_wheel: "Filter wheel",
  guider: "Guider",
  weather: "Weather",
  safety_monitor: "Safety monitor",
  rotator: "Rotator",
  cover_calibrator: "Cover calibrator",
  switch: "Switch",
  dome: "Dome",
};

/** "Mount alerts: no mount configured" (plan 4.7). */
export function suppressedClasses(inputs: AlertInputs): SuppressedClass[] {
  const out: SuppressedClass[] = [];
  for (const [kind, configured] of Object.entries(inputs.suppression?.configured ?? {})) {
    if (configured) continue;
    const label = CLASS_LABEL[kind] ?? kind;
    out.push({ class: kind, text: `${label} alerts: no ${label.toLowerCase()} configured` });
  }
  const unavailable = inputs.suppression?.measurementsUnavailable;
  if (unavailable) out.push({ class: "measurement", text: `Measurement alerts: ${unavailable}` });
  return out;
}

// ── Lifecycle ────────────────────────────────────────────────────────────

export type AlertLifecycle = "active-unacknowledged" | "active-acknowledged" | "cleared-unacknowledged" | "cleared";

export interface AlertEntry extends AlertCondition {
  latched: boolean;
  state: AlertLifecycle;
  /** When the store raised this occurrence: "newest" and flood counting use it. */
  raisedAt: number;
  acknowledgedAt: number | null;
  clearedAt: number | null;
}

export type ShelfDuration = "15m" | "1h" | "session";

export const SHELF_DURATIONS: Readonly<Record<ShelfDuration, number | null>> = {
  "15m": 15 * 60_000,
  "1h": 60 * 60_000,
  session: null,
};

export interface Shelf {
  shelvedAt: number;
  /** Null: the rest of the session. */
  until: number | null;
}

export interface RaiseRecord {
  key: string;
  at: number;
  severity: AlertSeverity;
}

export interface AlertState {
  entries: Readonly<Record<string, AlertEntry>>;
  /** By key, so a shelved alert that clears and returns stays shelved until expiry. */
  shelves: Readonly<Record<string, Shelf>>;
  /** Raises inside the flood window. */
  raises: readonly RaiseRecord[];
  suppressed: readonly SuppressedClass[];
}

export function emptyAlertState(): AlertState {
  return { entries: {}, shelves: {}, raises: [], suppressed: [] };
}

function rank(severity: AlertSeverity): number {
  return SEVERITY_RANK[severity];
}

function raiseEntry(condition: AlertCondition, now: number): AlertEntry {
  return {
    ...condition,
    latched: condition.latched === true,
    state: "active-unacknowledged",
    raisedAt: now,
    acknowledgedAt: null,
    clearedAt: null,
  };
}

function sameContent(entry: AlertEntry, condition: AlertCondition): boolean {
  return entry.severity === condition.severity
    && entry.source === condition.source
    && entry.title === condition.title
    && entry.evidence === condition.evidence
    && entry.action?.id === condition.action?.id
    && entry.action?.label === condition.action?.label;
}

/** Refresh an ongoing occurrence; a rise in severity asks for acknowledgement again. */
function updateEntry(entry: AlertEntry, condition: AlertCondition): AlertEntry {
  if (sameContent(entry, condition)) return entry;
  const escalated = rank(condition.severity) > rank(entry.severity) && entry.state === "active-acknowledged";
  return {
    ...entry,
    severity: condition.severity,
    source: condition.source,
    title: condition.title,
    evidence: condition.evidence,
    action: condition.action,
    ...(escalated ? { state: "active-unacknowledged" as const, acknowledgedAt: null } : {}),
  };
}

/**
 * Drop expired shelves and Critical ones. An expired shelf re-presents an
 * acknowledged active alert, writing it into `entries` (the caller's copy).
 */
function settleShelves(entries: Record<string, AlertEntry>, shelves: Readonly<Record<string, Shelf>>, now: number): Record<string, Shelf> {
  const next: Record<string, Shelf> = {};
  for (const [key, shelf] of Object.entries(shelves)) {
    const entry = entries[key];
    if (entry?.severity === "critical") continue; // Critical cannot be shelved, even after escalating
    if (shelf.until !== null && now >= shelf.until) {
      // "Returns when the shelf expires": still active means back in the banner.
      if (entry?.state === "active-acknowledged") entries[key] = { ...entry, state: "active-unacknowledged", acknowledgedAt: null };
      continue;
    }
    next[key] = shelf;
  }
  return next;
}

/**
 * Apply one derivation. A key seen for the first time, or again after it
 * cleared, raises a new occurrence. A key no longer derived clears, unless
 * it is latched or its source is held.
 */
export function syncAlerts(
  state: AlertState,
  conditions: readonly AlertCondition[],
  now: number,
  held: Iterable<AlertSource> = [],
): AlertState {
  const heldSet = new Set(held);
  const entries: Record<string, AlertEntry> = {};
  const raises = state.raises.filter((raise) => now - raise.at < FLOOD_WINDOW_MS);
  const seen = new Set<string>();

  for (const condition of conditions) {
    if (seen.has(condition.key)) continue; // one alert per key per derivation
    seen.add(condition.key);
    const previous = state.entries[condition.key];
    const reraise = previous === undefined
      || (!previous.latched && (previous.state === "cleared" || previous.state === "cleared-unacknowledged"));
    if (reraise) {
      entries[condition.key] = raiseEntry(condition, now);
      raises.push({ key: condition.key, at: now, severity: condition.severity });
    } else if (previous.state === "cleared") {
      entries[condition.key] = previous; // acknowledged latched event: still reported, never raised twice
    } else {
      entries[condition.key] = updateEntry(previous, condition);
    }
  }

  for (const [key, previous] of Object.entries(state.entries)) {
    if (seen.has(key)) continue;
    if (heldSet.has(previous.source)) {
      entries[key] = previous;
      continue;
    }
    switch (previous.state) {
      case "active-unacknowledged":
        entries[key] = previous.latched ? previous : { ...previous, state: "cleared-unacknowledged", clearedAt: now };
        break;
      case "active-acknowledged":
        entries[key] = { ...previous, state: "cleared", clearedAt: now };
        break;
      case "cleared-unacknowledged":
        entries[key] = previous;
        break;
      case "cleared":
        break; // done: pruned
    }
  }

  const shelves = settleShelves(entries, state.shelves, now);
  return { ...state, entries, shelves, raises };
}

export function acknowledgeAlert(state: AlertState, key: string, now: number): AlertState {
  const entry = state.entries[key];
  if (!entry) return state;
  let next: AlertEntry;
  switch (entry.state) {
    case "active-unacknowledged":
      // A latched event has no condition left to watch, so acknowledging ends it.
      next = entry.latched
        ? { ...entry, state: "cleared", acknowledgedAt: now, clearedAt: now }
        : { ...entry, state: "active-acknowledged", acknowledgedAt: now };
      break;
    case "cleared-unacknowledged":
      next = { ...entry, state: "cleared", acknowledgedAt: now };
      break;
    default:
      return state;
  }
  return { ...state, entries: { ...state.entries, [key]: next } };
}

export function acknowledgeAll(state: AlertState, now: number): AlertState {
  let next = state;
  for (const key of Object.keys(state.entries)) next = acknowledgeAlert(next, key, now);
  return next;
}

/** Anything below Critical can be shelved. */
export function canShelve(entry: Pick<AlertEntry, "severity">): boolean {
  return entry.severity !== "critical";
}

export function shelveAlert(state: AlertState, key: string, duration: ShelfDuration, now: number): AlertState {
  const entry = state.entries[key];
  if (!entry || !canShelve(entry)) return state;
  const ms = SHELF_DURATIONS[duration];
  return { ...state, shelves: { ...state.shelves, [key]: { shelvedAt: now, until: ms === null ? null : now + ms } } };
}

export function unshelveAlert(state: AlertState, key: string): AlertState {
  if (!(key in state.shelves)) return state;
  const shelves = { ...state.shelves };
  delete shelves[key];
  return { ...state, shelves };
}

/** Expire shelves without a new derivation (a 1 Hz tick). */
export function expireShelves(state: AlertState, now: number): AlertState {
  const entries = { ...state.entries };
  const shelves = settleShelves(entries, state.shelves, now);
  const unchanged = Object.keys(shelves).length === Object.keys(state.shelves).length
    && Object.keys(entries).every((key) => entries[key] === state.entries[key]);
  return unchanged ? state : { ...state, entries, shelves };
}

// ── Selection ────────────────────────────────────────────────────────────

export function shelfOf(state: AlertState, key: string, now: number): Shelf | null {
  const shelf = state.shelves[key];
  if (!shelf) return null;
  if (state.entries[key]?.severity === "critical") return null;
  return shelf.until === null || now < shelf.until ? shelf : null;
}

/** Most severe first, then newest. */
function compareAlerts(a: AlertEntry, b: AlertEntry): number {
  return rank(b.severity) - rank(a.severity)
    || b.raisedAt - a.raisedAt
    || b.since - a.since
    || (a.key < b.key ? -1 : a.key > b.key ? 1 : 0);
}

/** Unacknowledged and not shelved, in banner order. */
export function bannerCandidates(state: AlertState, now: number): AlertEntry[] {
  return Object.values(state.entries)
    .filter((entry) => (entry.state === "active-unacknowledged" || entry.state === "cleared-unacknowledged")
      && shelfOf(state, entry.key, now) === null)
    .sort(compareAlerts);
}

export interface FloodSummary {
  /** Raises in the window, shelved alerts excluded. */
  count: number;
  windowMs: number;
  severity: AlertSeverity;
  title: string;
  evidence: string;
  /** The alert the banner would show without the flood. */
  top: AlertEntry;
}

/** More than `FLOOD_THRESHOLD` raises in `FLOOD_WINDOW_MS` collapse into one summary (EEMUA). */
export function selectFlood(state: AlertState, now: number): FloodSummary | null {
  const candidates = bannerCandidates(state, now);
  if (candidates.length === 0) return null;
  const recent = state.raises.filter((raise) => now - raise.at < FLOOD_WINDOW_MS && shelfOf(state, raise.key, now) === null);
  if (recent.length <= FLOOD_THRESHOLD) return null;
  const top = candidates[0];
  let severity: AlertSeverity = top.severity;
  for (const raise of recent) if (rank(raise.severity) > rank(severity)) severity = raise.severity;
  return {
    count: recent.length,
    windowMs: FLOOD_WINDOW_MS,
    severity,
    title: `Alert flood: ${recent.length} alerts in ${FLOOD_WINDOW_MS / 60_000} min`,
    evidence: `Most severe: ${top.title}`,
    top,
  };
}

export type Banner = { kind: "alert"; alert: AlertEntry } | { kind: "flood"; flood: FloodSummary };

/** One banner at a time: the flood summary, or the most severe, then newest, unacknowledged alert. */
export function selectBanner(state: AlertState, now: number): Banner | null {
  const flood = selectFlood(state, now);
  if (flood) return { kind: "flood", flood };
  const top = bannerCandidates(state, now)[0];
  return top ? { kind: "alert", alert: top } : null;
}

export interface AlertListItem extends AlertEntry {
  /** The shelf in force, with its expiry. Shelved alerts stay listed. */
  shelf: Shelf | null;
}

/** The Alert Center: everything not yet Cleared, shelved ones included. */
export function selectAlertList(state: AlertState, now: number): AlertListItem[] {
  return Object.values(state.entries)
    .filter((entry) => entry.state !== "cleared")
    .sort(compareAlerts)
    .map((entry) => ({ ...entry, shelf: shelfOf(state, entry.key, now) }));
}

/** The bell count: unacknowledged and not shelved. */
export function unacknowledgedCount(state: AlertState, now: number): number {
  return bannerCandidates(state, now).length;
}

/**
 * Alerts for the assertive live region (plan 4.7, ARIA): new or escalated
 * Serious and Critical alerts, active, unacknowledged and not shelved.
 */
export function newAssertiveAlerts(previous: AlertState, next: AlertState, now: number): AlertEntry[] {
  return Object.values(next.entries)
    .filter((entry) => {
      if (entry.state !== "active-unacknowledged" || rank(entry.severity) < rank("serious")) return false;
      if (shelfOf(next, entry.key, now) !== null) return false;
      const before = previous.entries[entry.key];
      return before === undefined
        || before.raisedAt !== entry.raisedAt
        || rank(entry.severity) > rank(before.severity)
        || before.state !== "active-unacknowledged"
        // Back from a shelf.
        || (entry.key in previous.shelves && !(entry.key in next.shelves));
    })
    .sort(compareAlerts);
}

// ── Store ────────────────────────────────────────────────────────────────

export interface AlertStore extends AlertState {
  /** Derive from facts and apply: the usual 1 Hz call. */
  update: (inputs: AlertInputs) => void;
  sync: (conditions: readonly AlertCondition[], held?: readonly AlertSource[]) => void;
  acknowledge: (key: string) => void;
  acknowledgeAll: () => void;
  shelve: (key: string, duration: ShelfDuration) => void;
  unshelve: (key: string) => void;
  /** Expire shelves between derivations. */
  tick: () => void;
}

function stateOf(store: AlertState): AlertState {
  return { entries: store.entries, shelves: store.shelves, raises: store.raises, suppressed: store.suppressed };
}

/** The clock is injected so tests and the shared status clock (plan 7.3) drive it. */
export function createAlertStore(clock: () => number) {
  return create<AlertStore>()((set) => ({
    ...emptyAlertState(),
    update: (inputs) => set((store) => {
      const now = clock();
      const suppressed = suppressedClasses(inputs);
      // Keep the array identity while nothing changed, so subscribers do not re-render every second.
      const same = suppressed.length === store.suppressed.length
        && suppressed.every((entry, i) => entry.class === store.suppressed[i].class && entry.text === store.suppressed[i].text);
      return { ...syncAlerts(stateOf(store), deriveAlerts(inputs, now), now, heldSources(inputs)), suppressed: same ? store.suppressed : suppressed };
    }),
    sync: (conditions, held = []) => set((store) => syncAlerts(stateOf(store), conditions, clock(), held)),
    acknowledge: (key) => set((store) => acknowledgeAlert(stateOf(store), key, clock())),
    acknowledgeAll: () => set((store) => acknowledgeAll(stateOf(store), clock())),
    shelve: (key, duration) => set((store) => shelveAlert(stateOf(store), key, duration, clock())),
    unshelve: (key) => set((store) => unshelveAlert(stateOf(store), key)),
    tick: () => set((store) => expireShelves(stateOf(store), clock())),
  }));
}

export const useAlertStore = createAlertStore(() => Date.now());
