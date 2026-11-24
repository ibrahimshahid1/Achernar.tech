/*
 * The alert feed adapter (redesign plan 4.7): from the app's stores to the
 * plain facts `lib/alerts.ts` derives alerts from.
 *
 * Two pure steps, called on every clock tick by `useAlertFeed`:
 *
 * 1. `trackSession` keeps what only this page session knows: whether the
 *    link was ever Live and when it last was, what was in progress then,
 *    which devices were connected at some point, what each was doing when
 *    last seen connected, which device classes this rig has, and when live
 *    view was seen turning on. Without a fresh status nothing changes: the
 *    facts hold.
 * 2. `buildAlertInputs` turns those facts and the current sources into
 *    `AlertInputs`. A source whose facts are unknown right now (no fresh
 *    status; no viewer subscribed, so frame arrival is unobservable) is
 *    passed as `null`, so its alerts hold their state (alerts.ts): an alarm
 *    returns to normal only when normal is observed.
 */

import { create } from "zustand";
import {
  activityInProgress,
  type ActivityInProgress,
  type AlertInputs,
  type CameraAlertFacts,
  type CaptureWarningFacts,
  type CommandOutcomeFacts,
  type DeviceFacts,
  type MeasurementFacts,
  type PreviewFacts,
} from "@/lib/alerts";
import { DEVICE_KINDS, DEVICE_NOUN, normaliseKind, type DeviceKind } from "@/lib/commands/daemonErrors";
import { describe, type CommandRecord } from "@/lib/commands/lifecycle";
import type { ReconnectRejection } from "@/lib/commands/reconnect";
import type { SessionCapture } from "@/lib/captures/sessionCaptures";
import type { PreviewStats } from "@/lib/preview/stats";
import { epochMs, reasonText } from "@/lib/status/statusView";
import type { DeviceHealthEntry, EquipmentState } from "@/types/achernar";

// ── Session facts ────────────────────────────────────────────────────────

export interface SessionFacts {
  /** When the last fresh status arrived; null until the link is first Live ("Was Live"). */
  lastFreshAt: number | null;
  /** What that status showed in progress. */
  activityAtLastFresh: ActivityInProgress | null;
  /** Kinds seen connected in this page session. */
  connected: Readonly<Partial<Record<DeviceKind, true>>>;
  /** What each kind was doing at the last fresh status that showed it connected; null when idle. */
  activity: Readonly<Partial<Record<DeviceKind, string | null>>>;
  /** Kinds this rig has: a device block, a health entry, or a connection this session. */
  configured: Readonly<Partial<Record<DeviceKind, boolean>>>;
  /** When live view was seen turning on; null while it is off. */
  liveViewSince: number | null;
}

export const EMPTY_SESSION_FACTS: SessionFacts = Object.freeze({
  lastFreshAt: null,
  activityAtLastFresh: null,
  connected: {},
  activity: {},
  configured: {},
  liveViewSince: null,
});

interface Connectable {
  connected?: boolean;
}

/** The status block for a kind (`guider` is also sent as `guiding`). */
export function deviceBlock(status: EquipmentState, kind: DeviceKind): Connectable | null | undefined {
  if (kind === "guider") return status.guider ?? status.guiding;
  return (status as unknown as Record<string, Connectable | null | undefined>)[kind];
}

/** `device_health` entries by the daemon's kind names. */
export function healthByKind(status: EquipmentState): Partial<Record<DeviceKind, DeviceHealthEntry>> {
  const out: Partial<Record<DeviceKind, DeviceHealthEntry>> = {};
  for (const [key, entry] of Object.entries(status.device_health ?? {})) {
    const kind = normaliseKind(key);
    if (kind && entry) out[kind] = entry;
  }
  return out;
}

/** What a connected device is doing that makes losing it Critical (plan 4.2 rule 4), or null. */
export function deviceActivity(kind: DeviceKind, status: EquipmentState): string | null {
  const busy = status.busy;
  switch (kind) {
    case "camera": {
      const camera = status.camera;
      if (camera?.exposing === true || camera?.status === "exposing" || camera?.status === "downloading") return "exposing";
      return null;
    }
    case "mount":
      if (status.mount?.slewing === true || busy?.slewing === true) return "slewing";
      if (busy?.parking === true) return "parking";
      if (busy?.flipping === true) return "flipping";
      if (busy?.centering === true) return "centering";
      return null;
    case "focuser":
      if (status.focuser?.moving === true) return "moving";
      if (busy?.autofocus === true) return "running autofocus";
      return null;
    case "filter_wheel":
      if (status.filter_wheel?.moving === true || busy?.filter_changing === true) return "changing filter";
      return null;
    default:
      return null;
  }
}

function sameRecord<T>(a: Readonly<Partial<Record<string, T>>>, b: Readonly<Partial<Record<string, T>>>): boolean {
  const ka = Object.keys(a);
  return ka.length === Object.keys(b).length && ka.every((k) => a[k] === b[k]);
}

export interface SessionInput {
  /** Fresh status only (statusStore `data`). */
  data: EquipmentState | undefined;
  /** When it arrived (statusStore `fetchedAt`). */
  fetchedAt: number;
}

/**
 * The daemon publishes a `device_health` entry for every kind, configured or
 * not ({connected: false, status: "disconnected"} and nulls), so an entry
 * alone is no evidence. A connection, a probe or an error is.
 */
export function healthShowsDevice(entry: { connected?: boolean | null; connection_id?: string | null; last_checked_at?: unknown; last_error?: string | null; failure_class?: unknown } | null | undefined): boolean {
  if (!entry) return false;
  return entry.connected === true
    || (typeof entry.connection_id === "string" && entry.connection_id.length > 0)
    || entry.last_checked_at != null
    || entry.last_error != null
    || entry.failure_class != null;
}

/** Advance the session facts by one observation. Returns `prev` itself when nothing changed. */
export function trackSession(prev: SessionFacts, input: SessionInput, now: number): SessionFacts {
  const data = input.data;
  if (!data) return prev;
  const lastFreshAt = input.fetchedAt > 0 ? input.fetchedAt : now;
  const activityAtLastFresh = activityInProgress(data);
  const health = healthByKind(data);
  const connected: Partial<Record<DeviceKind, true>> = { ...prev.connected };
  const activity: Partial<Record<DeviceKind, string | null>> = { ...prev.activity };
  const configured: Partial<Record<DeviceKind, boolean>> = { ...prev.configured };
  for (const kind of DEVICE_KINDS) {
    const block = deviceBlock(data, kind);
    const entry = health[kind];
    const isConnected = block?.connected === true || entry?.connected === true;
    if (isConnected) {
      connected[kind] = true;
      // Only while connected: after a loss it keeps what the device was doing when last seen.
      activity[kind] = deviceActivity(kind, data);
    }
    configured[kind] = block != null || healthShowsDevice(entry) || connected[kind] === true;
  }
  const streaming = data.camera?.streaming === true || data.camera?.status === "streaming";
  const liveViewSince = streaming ? prev.liveViewSince ?? now : null;

  const next: SessionFacts = {
    lastFreshAt,
    activityAtLastFresh,
    connected: sameRecord(connected, prev.connected) ? prev.connected : connected,
    activity: sameRecord(activity, prev.activity) ? prev.activity : activity,
    configured: sameRecord(configured, prev.configured) ? prev.configured : configured,
    liveViewSince,
  };
  const unchanged = next.lastFreshAt === prev.lastFreshAt
    && next.activityAtLastFresh === prev.activityAtLastFresh
    && next.connected === prev.connected
    && next.activity === prev.activity
    && next.configured === prev.configured
    && next.liveViewSince === prev.liveViewSince;
  return unchanged ? prev : next;
}

/** The app's session facts, written by `useAlertFeed`, read by the link chip and status bar. */
export const useSessionFacts = create<{ facts: SessionFacts }>(() => ({ facts: EMPTY_SESSION_FACTS }));

/** Words for "Link lost during …" (mapDaemonLink `activeAtLoss`). */
export const ACTIVITY_WORDS: Readonly<Record<ActivityInProgress, string>> = {
  exposure: "exposure",
  motion: "motion",
  run: "autofocus run",
};

// ── Inputs ───────────────────────────────────────────────────────────────

export interface FeedSources {
  /** Fresh status only. */
  data: EquipmentState | undefined;
  preview: Pick<PreviewStats, "subscribers" | "waitingSince" | "lastFreshFrameAt" | "consistentSkewMs">;
  /** The telemetry socket URL for this page; null when measurements are not reachable from here (plan 4.6). */
  measurementsUrl: string | null;
  /** When the shell began holding the vision feed. */
  feedSince: number | null;
  /** When the latest observation of any status arrived. */
  lastObservationAt: number | null;
  /** The last `409 camera_reconnect_required`, still applying (activeReconnectRejection). */
  reconnect: ReconnectRejection | null;
  /** Command records, any state; only terminal Rejected and Indeterminate ones become alerts. */
  records: readonly CommandRecord[];
  /** The registry label for an action ("Start live view"). */
  actionLabel(action: string): string | undefined;
  /** Captures this page received (since the shell mounted). */
  captures: readonly SessionCapture[];
}

export const MEASUREMENTS_UNREACHABLE = "not reachable over the relay";

function latest(...times: Array<number | null | undefined>): number | null {
  let best: number | null = null;
  for (const t of times) if (typeof t === "number" && Number.isFinite(t) && (best === null || t > best)) best = t;
  return best;
}

function deviceFacts(data: EquipmentState, facts: SessionFacts): DeviceFacts[] {
  const health = healthByKind(data);
  const out: DeviceFacts[] = [];
  for (const kind of DEVICE_KINDS) {
    const entry = health[kind];
    const block = deviceBlock(data, kind) as (Connectable & { reason?: string | null }) | null | undefined;
    const seen = facts.connected[kind] === true;
    if (!entry && !seen) continue;
    const disconnected = entry ? entry.connected === false : block?.connected !== true;
    out.push({
      kind,
      label: DEVICE_NOUN[kind],
      connectedThisSession: seen,
      disconnected,
      lastError: reasonText(entry?.last_error) ?? reasonText(entry?.reason) ?? reasonText(block?.reason) ?? null,
      lastCheckedAt: epochMs(entry?.last_checked_at),
      activityWhenLost: facts.activity[kind] ?? null,
    });
  }
  return out;
}

function cameraFacts(data: EquipmentState, reconnect: ReconnectRejection | null): CameraAlertFacts {
  const camera = data.camera;
  const connectionId = reasonText(camera?.connection_id) ?? null;
  return {
    activity: camera?.status ?? null,
    connectionId,
    lastError: reasonText(camera?.last_error),
    reconnectRejection: reconnect && reconnect.connectionId !== null
      ? { connectionId: reconnect.connectionId, at: reconnect.at, message: reconnect.message }
      : null,
  };
}

function previewFacts(data: EquipmentState, sources: FeedSources, facts: SessionFacts): PreviewFacts | null {
  const streaming = data.camera?.streaming === true;
  if (!streaming) return { liveViewOn: false, waitingSince: null, lastFreshFrameAt: sources.preview.lastFreshFrameAt };
  // No viewer: the preview service is closed, so frame arrival is not observable. Hold.
  if (sources.preview.subscribers <= 0) return null;
  return {
    liveViewOn: true,
    waitingSince: latest(sources.preview.waitingSince, facts.liveViewSince),
    lastFreshFrameAt: sources.preview.lastFreshFrameAt,
  };
}

function measurementFacts(data: EquipmentState, sources: FeedSources, facts: SessionFacts): MeasurementFacts {
  const liveViewOn = data.camera?.streaming === true;
  if (sources.measurementsUrl === null) return { liveViewOn, reachable: false, waitingSince: null, lastObservationAt: null };
  return {
    liveViewOn,
    reachable: true,
    waitingSince: latest(facts.liveViewSince, sources.feedSince),
    lastObservationAt: sources.lastObservationAt,
  };
}

function commandFacts(records: readonly CommandRecord[], actionLabel: FeedSources["actionLabel"], now: number): CommandOutcomeFacts[] {
  const out: CommandOutcomeFacts[] = [];
  for (const record of records) {
    if (record.state !== "rejected" && record.state !== "indeterminate") continue;
    const label = actionLabel(record.action);
    const shown = describe(record, { actionLabel: label, now });
    const detail = [shown.label, shown.plain, shown.detail].filter((part): part is string => Boolean(part)).join(" · ");
    out.push({
      id: record.id,
      action: record.action,
      label: label ?? record.action,
      outcome: record.state,
      at: record.settledAt ?? record.respondedAt ?? record.createdAt,
      detail: detail || null,
    });
  }
  return out;
}

function captureFacts(captures: readonly SessionCapture[]): CaptureWarningFacts[] {
  const out: CaptureWarningFacts[] = [];
  for (const capture of captures) {
    const warnings = capture.result?.metadata?.warnings ?? [];
    if (warnings.length > 0) out.push({ captureId: capture.id, at: capture.at, warnings });
  }
  return out;
}

const SUPPRESSIBLE: readonly DeviceKind[] = ["camera", "mount", "focuser", "filter_wheel", "guider"];

/** The AlertInputs for one tick. Pure. */
export function buildAlertInputs(sources: FeedSources, facts: SessionFacts, now: number): AlertInputs {
  const data = sources.data;
  const configured: Record<string, boolean> = {};
  if (facts.lastFreshAt !== null) for (const kind of SUPPRESSIBLE) configured[kind] = facts.configured[kind] === true;
  return {
    link: {
      everLive: facts.lastFreshAt !== null,
      lastFreshAt: facts.lastFreshAt,
      activityAtLastFresh: facts.activityAtLastFresh,
    },
    devices: data ? deviceFacts(data, facts) : null,
    camera: data ? cameraFacts(data, sources.reconnect) : null,
    preview: data ? previewFacts(data, sources, facts) : null,
    measurements: data ? measurementFacts(data, sources, facts) : null,
    commands: commandFacts(sources.records, sources.actionLabel, now),
    captures: captureFacts(sources.captures),
    clock: sources.preview.subscribers > 0 ? { medianOffsetMs: sources.preview.consistentSkewMs } : null,
    suppression: {
      configured,
      measurementsUnavailable: sources.measurementsUrl === null ? MEASUREMENTS_UNREACHABLE : null,
    },
  };
}
