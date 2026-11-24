/*
 * What the viewport shows (plan 6.1.12, rows that need no M6 data). Pure:
 * the inputs are fresh status (through the capability context's camera
 * facts), the live-view command in flight, the preview service's state and
 * the display freeze. The frame is shown only when a row says so.
 */

import type { CameraFacts } from "@/lib/capabilities";
import { formatAge, spaceFor } from "@/lib/format";
import { cameraActivityFromStatus, mapCameraActivity, RECONNECT_REQUIRED_LABEL } from "@/lib/status/mapCamera";
import { reasonText, withReason, type StatusView } from "@/lib/status/statusView";
import type { EquipmentState } from "@/types/achernar";

/** "Live view on: waiting for frames" turns Caution after this long (plan 6.1.12). */
export const WAITING_CAUTION_MS = 3000;
/** Frames older than this are cleared (shouldShowPreview); the gap is then reported. */
export const NO_FRESH_FRAME_MS = 3000;

export type ViewportStateId =
  | "no-link"
  | "no-camera"
  | "reconnect-required"
  | "camera-error"
  | "frozen"
  | "receiving"
  | "starting"
  | "live-view-off"
  | "clock-skew"
  | "no-fresh-frame"
  | "waiting";

export type ViewportAction = "open-equipment" | "start-live-view" | "camera-tab" | "diagnostics";

export interface ViewportState extends Omit<StatusView, "action"> {
  id: ViewportStateId;
  /** The canvas is visible. Every other row hides it, so no stale picture is ever shown. */
  showFrame: boolean;
  action: ViewportAction | null;
  /** One more sentence under the chip. */
  note?: string;
}

export interface ViewportInput {
  /** Wall ms. */
  now: number;
  /** Fresh status exists. */
  linkLive: boolean;
  /** From the capability context: null while status is not fresh. */
  camera: CameraFacts | null;
  /** camera.start_stream is in flight. */
  startInFlight: boolean;
  /** The preview service has a fresh frame shown. */
  frameShown: boolean;
  /** The display is frozen on a held frame. */
  frozen: boolean;
  waitingSince: number | null;
  lastFreshFrameAt: number | null;
  /** Frames arrive but fail freshness on a steady offset (lib/telemetry/clock). */
  consistentSkewMs: number | null;
}

export const NO_LINK_LABEL = "No daemon link: hardware state unknown";

/** "4.2 s": the skew, one decimal, unsigned. */
export function formatSkew(ms: number): string {
  return `${(Math.abs(ms) / 1000).toFixed(1)}${spaceFor(false)}s`;
}

export function selectViewportState(input: ViewportInput): ViewportState {
  const frameVisible = input.frameShown || input.frozen;
  const camera = input.camera;

  if (!input.linkLive || camera === null) {
    // Frames have their own freshness; without status the hardware is unknown,
    // which the banner says (viewportBanners).
    if (frameVisible) {
      return { id: input.frozen ? "frozen" : "receiving", level: "unknown", label: NO_LINK_LABEL, showFrame: true, action: null };
    }
    return { id: "no-link", level: "unknown", label: NO_LINK_LABEL, showFrame: false, action: null };
  }
  if (!camera.connected) {
    return { id: "no-camera", level: "off", label: "No camera connected", showFrame: false, action: "open-equipment" };
  }
  if (camera.reconnectRequired) {
    const detail = reasonText(camera.lastError);
    return {
      id: "reconnect-required",
      level: "serious",
      label: RECONNECT_REQUIRED_LABEL,
      ...(detail === null ? {} : { detail }),
      showFrame: false,
      action: "camera-tab",
    };
  }
  if (camera.activity === "error") {
    return {
      id: "camera-error",
      level: "serious",
      label: withReason("Camera error", camera.lastError),
      showFrame: false,
      action: "open-equipment",
    };
  }
  if (input.frozen) return { id: "frozen", level: "standby", label: "Display frozen", showFrame: true, action: null };
  if (input.frameShown) return { id: "receiving", level: "normal", label: "Receiving", showFrame: true, action: null };
  if (input.startInFlight && !camera.streaming) {
    return { id: "starting", level: "active", label: "Starting live view…", showFrame: false, action: null };
  }
  if (!camera.streaming) {
    return { id: "live-view-off", level: "off", label: "Live view off", showFrame: false, action: "start-live-view" };
  }
  if (input.consistentSkewMs !== null) {
    const skew = formatSkew(input.consistentSkewMs);
    return {
      id: "clock-skew",
      level: "caution",
      label: `Timestamps are ${skew} off this device's clock`,
      note: `Frames are arriving, but their timestamps are ${skew} off this device's clock. Check time sync.`,
      showFrame: false,
      action: "diagnostics",
    };
  }
  const since = input.waitingSince ?? input.now;
  const last = input.lastFreshFrameAt;
  if (last !== null && last >= since && input.now - last > NO_FRESH_FRAME_MS) {
    return { id: "no-fresh-frame", level: "caution", label: `No fresh frame for ${formatAge(input.now - last)}`, showFrame: false, action: null };
  }
  return {
    id: "waiting",
    level: input.now - since > WAITING_CAUTION_MS ? "caution" : "active",
    label: "Live view on: waiting for frames",
    showFrame: false,
    action: null,
  };
}

export interface ViewportBanner extends StatusView {
  key: "no-link" | "exposing";
}

/** Bands over a shown frame: no daemon link, and a capture in progress (plan 6.1.12). */
export function viewportBanners(state: ViewportState, status: EquipmentState | undefined): ViewportBanner[] {
  const banners: ViewportBanner[] = [];
  if (!state.showFrame) return banners;
  if (state.level === "unknown" && state.label === NO_LINK_LABEL) {
    banners.push({ key: "no-link", level: "unknown", label: NO_LINK_LABEL });
  }
  const cam = status?.camera;
  if (cam && (cam.status === "exposing" || cam.exposing === true)) {
    const view = mapCameraActivity({ ...cameraActivityFromStatus(cam), activity: "exposing" });
    banners.push({ key: "exposing", ...view });
  }
  return banners;
}
