/*
 * Camera status (redesign plan 4.2 rule 5, 4.3).
 *
 * The daemon's camera `status` (`/status`) and `activity` (`GET /camera`) are
 * the same `CameraActivity` enum (daemon `state.rs`). Neither payload carries
 * the exposure duration, only `progress` / `exposure_progress` (0..1, a
 * wall-clock estimate), so "est. n of N s" needs the duration from the
 * command that started the capture.
 */

import type { CameraDescriptor } from "@/api/achernar";
import { formatEstimate, formatEstimatedProgress, formatPercent, isDisplayable, roundTo } from "@/lib/format";
import type { EquipmentState } from "@/types/achernar";
import { reasonText, withReason, type StatusView } from "./statusView";

export type CameraActivity = CameraDescriptor["activity"];

/** The `/status` camera block. */
export type StatusCamera = NonNullable<EquipmentState["camera"]>;

/** What the activity mappers read, from either `/status` or `GET /camera`. */
export interface CameraActivityInput {
  activity: CameraActivity | null | undefined;
  connection_id?: string | null;
  last_error?: string | null;
  /** 0..1 wall-clock estimate; only set while exposing. */
  progress?: number | null;
}

export interface CameraActivityOptions {
  /** The exposure the capture asked for, in seconds. The daemon does not publish it. */
  exposureSeconds?: number | null;
}

export function cameraActivityFromStatus(camera: StatusCamera): CameraActivityInput {
  return {
    activity: camera.status,
    connection_id: camera.connection_id,
    last_error: camera.last_error,
    progress: camera.progress,
  };
}

export function cameraActivityFromDescriptor(descriptor: CameraDescriptor): CameraActivityInput {
  return {
    activity: descriptor.activity,
    connection_id: descriptor.connection_id,
    last_error: descriptor.last_error,
    progress: descriptor.exposure_progress,
  };
}

/** The label the daemon's 409 `camera_reconnect_required` corresponds to (plan 4.3, S16). */
export const RECONNECT_REQUIRED_LABEL = "Stream state uncertain: reconnect required";

/**
 * `error` with a live connection id: the daemon refuses live view and capture
 * with 409 `camera_reconnect_required` until a new connection id appears
 * (daemon `api/camera.rs`, start_stream_control and capture).
 */
export function isReconnectRequired(input: CameraActivityInput): boolean {
  return input.activity === "error" && reasonText(input.connection_id) !== null;
}

function reconnectRequired(input: CameraActivityInput): StatusView {
  const detail = reasonText(input.last_error);
  return {
    level: "serious",
    label: RECONNECT_REQUIRED_LABEL,
    ...(detail === null ? {} : { detail }),
    action: "reconnect",
  };
}

function exposingDetail(progress: number | null | undefined, exposureSeconds: number | null | undefined): string | null {
  if (!isDisplayable(progress)) return null;
  const fraction = Math.min(1, Math.max(0, progress));
  if (isDisplayable(exposureSeconds) && exposureSeconds > 0) {
    // Rounded first: the formatter floors, and 0.29 × 100 is 28.999… in binary.
    return formatEstimatedProgress(roundTo(fraction * exposureSeconds, 6), exposureSeconds);
  }
  return formatEstimate(formatPercent(fraction * 100));
}

/** The Activity axis (plan 4.3, camera `status` / `activity` row). */
export function mapCameraActivity(input: CameraActivityInput, options: CameraActivityOptions = {}): StatusView {
  switch (input.activity) {
    case "disconnected":
      return { level: "off", label: "Disconnected" };
    case "connecting":
      return { level: "active", label: "Connecting…" };
    case "idle":
      return { level: "standby", label: "Idle" };
    case "streaming":
      return { level: "active", label: "Live view" };
    case "exposing": {
      const detail = exposingDetail(input.progress, options.exposureSeconds);
      return { level: "active", label: "Exposing", ...(detail === null ? {} : { detail }) };
    }
    case "downloading":
      // Reserved by the daemon; not emitted today.
      return { level: "active", label: "Downloading" };
    case "processing":
      return { level: "active", label: "Processing frame" };
    case "disconnecting":
      return { level: "active", label: "Disconnecting…" };
    case "error":
      if (isReconnectRequired(input)) return reconnectRequired(input);
      return { level: "serious", label: withReason("Error", input.last_error, "Camera error") };
    default:
      return { level: "unknown", label: "Camera state unknown" };
  }
}

export interface CameraDeviceOptions extends CameraActivityOptions {
  /** A camera was connected earlier in this page session. */
  wasConnected?: boolean;
}

/**
 * The camera's device row: what `EquipmentCardModel.status` used to say with
 * "nominal" / "warning" / "offline". A connected idle camera is Standby,
 * never Normal: nothing was measured (plan 4.2 rule 2).
 */
export function mapCameraDevice(
  camera: StatusCamera | null | undefined,
  options: CameraDeviceOptions = {},
): StatusView {
  if (!camera) {
    return options.wasConnected
      ? { level: "off", label: "Disconnected" }
      : { level: "not-configured", label: "Not configured" };
  }
  if (camera.connected !== true) return { level: "off", label: "Disconnected" };
  const input = cameraActivityFromStatus(camera);
  if (input.activity === "error") {
    if (isReconnectRequired(input)) return reconnectRequired(input);
    const detail = reasonText(input.last_error);
    return { level: "serious", label: "Camera error", ...(detail === null ? {} : { detail }) };
  }
  if (input.activity === "idle") return { level: "standby", label: "Connected", detail: "idle" };
  // An older daemon sends no activity: connected is known, idle is not.
  if (input.activity === undefined || input.activity === null) return { level: "standby", label: "Connected" };
  return mapCameraActivity(input, options);
}

/** The daemon's `streaming` flag is the camera mode, not frame arrival (plan 4.1). */
export function mapLiveViewFlag(streaming: boolean | null | undefined): StatusView {
  if (streaming === true) return { level: "active", label: "Live view on" };
  if (streaming === false) return { level: "off", label: "Live view off" };
  return { level: "unknown", label: "Live view state unknown" };
}

/** The persistent Simulator chip (plan 4.2 rule 5); `null` for a real driver. */
export function mapSimulator(driverId: string | null | undefined): StatusView | null {
  return driverId === "sim" ? { level: "caution", label: "Simulator" } : null;
}
