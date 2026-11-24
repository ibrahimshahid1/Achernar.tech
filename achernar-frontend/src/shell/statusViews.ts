/*
 * What the header and status bar say (redesign plan 5.4 items 3, 5, 6; 5.5).
 * Pure functions over the stores' values, so they are tested without a DOM.
 * Every state goes through a lib/status mapper where one exists.
 */

import { NARROW_NBSP } from "@/lib/format";
import { type CommandRecord, isTerminal } from "@/lib/commands/lifecycle";
import type { DeviceKind } from "@/lib/commands/daemonErrors";
import { mapCameraActivity, mapCameraDevice, cameraActivityFromStatus } from "@/lib/status/mapCamera";
import { mapDeviceHealth } from "@/lib/status/mapDeviceLink";
import { mapGuider } from "@/lib/status/mapGuider";
import { mapDaemonLink, transportLabel, type LinkTransport } from "@/lib/status/mapLink";
import { mapObservation } from "@/lib/status/mapObservation";
import type { StatusView } from "@/lib/status/statusView";
import type { SharedObservation } from "@/lib/telemetry/visionObservation";
import type { EquipmentState } from "@/types/achernar";
import { ACTIVITY_WORDS, healthByKind, type SessionFacts } from "./alertFeed";
import { PREVIEW_FRAME_STALE_MS } from "@/lib/status/mapPreview";

// ── Link ─────────────────────────────────────────────────────────────────

export interface LinkInput {
  now: number;
  /** Fresh status (statusStore `data`). */
  data: EquipmentState | undefined;
  fetchedAt: number;
  failed: boolean;
  lastGood: EquipmentState | undefined;
}

/** The link chip (plan 4.3 TopNav row), qualified: "Link live", never a bare "Live". */
export function linkView(input: LinkInput, facts: SessionFacts): StatusView {
  const fresh = input.data !== undefined;
  // The session facts update after render; a fresh status is its own evidence.
  const lastFreshAt = fresh && input.fetchedAt > 0 ? input.fetchedAt : facts.lastFreshAt;
  const view = mapDaemonLink({
    now: input.now,
    lastFreshAt,
    fresh,
    failed: input.failed || input.lastGood?.daemon_connected === false,
    activeAtLoss: facts.activityAtLastFresh ? ACTIVITY_WORDS[facts.activityAtLastFresh] : null,
  });
  if (view.label === "Live") return { ...view, label: "Link live" };
  if (view.label === "Stale") return { ...view, label: "Link stale" };
  return view;
}

/**
 * The rig chip's transport (plan 5.4 item 3): "Direct", "Via relay", or
 * mixed, "Via relay · measurements direct", when measurements reach this
 * page directly while commands go through the relay (plan 4.6). `compact`
 * (phones) names the command path only. Not a status.
 */
export function rigTransport(commands: LinkTransport, measurementsUrl: string | null, compact = false): string {
  const words = transportLabel(commands);
  return !compact && commands === "relay" && measurementsUrl !== null ? `${words} · measurements direct` : words;
}

// ── Activity sentence (plan 5.4 item 5) ──────────────────────────────────

export interface ActivityInput {
  data: EquipmentState | undefined;
  /** The in-flight capture's progress words ("Exposing · est. 42 of 120 s"); the daemon does not publish the duration. */
  captureProgress: string | null;
  preview: { subscribers: number; fps: number | null; lastFreshFrameAt: number | null };
  now: number;
}

/** The camera clause: "Live view on · Canon EOS R50", "Exposing · est. 42 of 120 s". */
function cameraClause(data: EquipmentState, input: ActivityInput): string {
  const camera = data.camera;
  const name = camera?.name?.trim() || null;
  if (input.captureProgress) return input.captureProgress;
  if (!camera || camera.connected !== true) return "No camera connected";
  const withName = (text: string) => (name ? `${text} · ${name}` : text);
  const streaming = camera.streaming === true || camera.status === "streaming";
  if (streaming && camera.status !== "exposing" && camera.status !== "processing" && camera.status !== "error") {
    let text = withName("Live view on");
    const { subscribers, fps, lastFreshFrameAt } = input.preview;
    const receiving = subscribers > 0 && fps !== null && fps > 0
      && lastFreshFrameAt !== null && input.now - lastFreshFrameAt <= PREVIEW_FRAME_STALE_MS;
    if (receiving) text += ` · receiving ${fps.toFixed(1)}${NARROW_NBSP}fps`;
    return text;
  }
  const words = (view: StatusView) => (view.detail ? `${view.label} · ${view.detail}` : view.label);
  switch (camera.status) {
    case "idle":
      return withName("Camera idle");
    case "connecting":
      return "Camera connecting…";
    case "disconnecting":
      return "Camera disconnecting…";
    case "error":
      // "Camera error · <last_error>", or "Stream state uncertain: reconnect required · <last_error>".
      return words(mapCameraDevice(camera));
    case undefined:
    case null:
      return withName("Camera connected");
    default:
      return words(mapCameraActivity(cameraActivityFromStatus(camera)));
  }
}

/**
 * The daemon's status in one line, or null when there is no fresh status
 * (the caller shows "—"). Frame arrival is added only while a viewer
 * subscribes to the preview service, because it closes otherwise.
 */
export function activitySentence(input: ActivityInput): string | null {
  const data = input.data;
  if (!data) return null;
  const clauses = [cameraClause(data, input)];
  if (data.mount?.connected === true && (data.mount.slewing === true || data.busy?.slewing === true)) clauses.push("Mount slewing");
  if (data.focuser?.connected === true && data.focuser.moving === true) clauses.push("Focuser moving");
  if (data.busy?.autofocus === true) clauses.push("Autofocus in progress");
  return clauses.join(" · ");
}

/** The in-flight capture's progress label, from the command records. */
export function captureProgressLabel(records: Readonly<Record<string, CommandRecord>>, order: readonly string[]): string | null {
  for (let i = order.length - 1; i >= 0; i--) {
    const record = records[order[i]];
    if (record?.action === "camera.capture" && !isTerminal(record.state)) return record.progress?.label ?? null;
  }
  return null;
}

// ── Devices (status bar, configured devices only) ────────────────────────

export const STATUS_BAR_DEVICES: readonly DeviceKind[] = ["camera", "mount", "focuser", "filter_wheel", "guider"];

const UNKNOWN: StatusView = { level: "unknown", label: "Unknown" };

/** One configured device's chip. Without a fresh status it is Unknown, never the last value. */
export function deviceView(kind: DeviceKind, data: EquipmentState | undefined, facts: SessionFacts): StatusView {
  if (!data) return UNKNOWN;
  const wasConnected = facts.connected[kind] === true;
  if (kind === "camera") return mapCameraDevice(data.camera, { wasConnected });
  if (kind === "guider") return mapGuider(data.guider ?? data.guiding);
  const health = healthByKind(data)[kind];
  const context = { wasConnected, activeAs: facts.activity[kind] ?? null, deviceLabel: kind === "filter_wheel" ? "Filter wheel" : kind.charAt(0).toUpperCase() + kind.slice(1) };
  if (kind === "mount") {
    const mount = data.mount;
    if (mount?.connected === true) {
      if (mount.slewing === true || data.busy?.slewing === true) return { level: "active", label: "Slewing" };
      if (mount.parked === true) return { level: "standby", label: "Connected", detail: "parked" };
      if (mount.tracking === true) return { level: "standby", label: "Connected", detail: "tracking" };
      return { level: "standby", label: "Connected" };
    }
  } else if (kind === "focuser") {
    const focuser = data.focuser;
    if (focuser?.connected === true) {
      if (focuser.moving === true) return { level: "active", label: "Moving" };
      if (focuser.moving === false) return { level: "standby", label: "Connected", detail: "idle" };
      return { level: "standby", label: "Connected" };
    }
  } else if (kind === "filter_wheel") {
    const wheel = data.filter_wheel;
    if (wheel?.connected === true) {
      if (wheel.moving === true || data.busy?.filter_changing === true) return { level: "active", label: "Moving" };
      return { level: "standby", label: "Connected", ...(wheel.filter ? { detail: wheel.filter } : {}) };
    }
  }
  if (health) return mapDeviceHealth(health, context);
  return wasConnected ? { level: "off", label: "Disconnected" } : { level: "not-configured", label: "Not configured" };
}

/**
 * The kinds the status bar lists: configured on this rig (plan 5.5). The
 * camera is always listed, as Observe's own device: "Not configured" there
 * is the answer to "why is there no image?".
 */
export function configuredDevices(facts: SessionFacts): DeviceKind[] {
  return STATUS_BAR_DEVICES.filter((kind) => kind === "camera" || facts.configured[kind] === true);
}

// ── Measurements (status bar) ────────────────────────────────────────────

export interface MeasurementInput {
  url: string | null;
  /** Socket open with a message in the last 3 s. */
  socketFresh: boolean;
  latest: SharedObservation | null;
  receivedAt: number | null;
  now: number;
}

/** "Measurements 0.8 s", "unavailable: preview format", "not reachable over the relay" (plan 5.5). */
export function measurementView(input: MeasurementInput): StatusView {
  if (input.url === null) return { level: "unsupported", label: "Measurements", detail: "not reachable over the relay" };
  if (!input.socketFresh) return { level: "active", label: "Measurements reconnecting…" };
  const obs = input.latest;
  if (!obs || input.receivedAt === null) return { level: "unknown", label: "Measurements", detail: "none yet" };
  const age = Math.max(0, input.now - input.receivedAt);
  if (obs.status === "AnalysisUnavailable") {
    const view = mapObservation({ status: obs.status, reason: obs.analysisUnavailableReason });
    return { level: "unknown", label: "Measurements", detail: view.label.replace(/^Analysis unavailable/, "unavailable") };
  }
  if (age > 3000) return { level: "stale", label: "Measurements stale", age };
  return { level: "normal", label: "Measurements", age };
}
