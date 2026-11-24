/*
 * Camera tab words and grouping (redesign plan 6.1.4, 6.1.12). Pure.
 */

import type { CamFormat, CamParam, DriverCapabilityReport } from "@/api/achernar";
import { linkReason, REASONS, type Capability, type CapabilityContext } from "@/lib/capabilities";
import { formatAgo, formatNumber, MIDDOT, TIMES, withUnit } from "@/lib/format";

/** Plan 6.1.12, "No daemon link". */
export const NO_LINK = "No daemon link: hardware state unknown";
/** Plan 6.0 empty state. */
export const NO_CAMERA = "No camera connected.";
export const OPEN_EQUIPMENT = "Open Equipment";
/** Plan 6.1.4: the daemon answers 409 camera_stream_already_running. */
export const FORMAT_LOCKED = "Stop live view to change format";
export const STILL_ONLY_OPTION = "Still only: one shutter actuation per frame";
export const COPY_UNAVAILABLE = "Copy unavailable here: select the text";
export const CONTROLS_LOADING = "Reading camera controls…";
export const NO_CONTROLS = "This camera reports no adjustable controls.";
/** No driver id in status or the descriptor, so there is nothing to reconnect with. */
export const DRIVER_UNKNOWN = "Driver not reported: reconnect from Equipment";

/** Kept verbatim from CameraControls (plan 4.4); shown when `driver_id === "gphoto2"`. */
export const GPHOTO2_LIVE_VIEW_HINT =
  "Live-view speed depends on camera shutter and lighting. A long shutter can slow the preview; " +
  "try a shorter shutter for smoother framing, then restore your exposure settings before capture.";

export type ControlGroup = NonNullable<CamParam["group"]>;
export const GROUP_ORDER: readonly ControlGroup[] = ["acquisition", "image", "cooling", "advanced"];
export const GROUP_TITLE: Readonly<Record<ControlGroup, string>> = {
  acquisition: "Acquisition",
  image: "Image",
  cooling: "Cooling",
  advanced: "Advanced",
};
/** The advanced group starts collapsed (plan 6.1.4). */
export const COLLAPSED_GROUPS: ReadonlySet<ControlGroup> = new Set(["advanced"]);

/** Never rendered (CameraControls behaviour): the retention policy owns it. */
export const HIDDEN_CONTROLS: ReadonlySet<string> = new Set(["keep_images"]);

export interface ControlSection {
  group: ControlGroup;
  controls: CamParam[];
}

/**
 * Controls by `group`, in the plan's order. An older daemon sends no group;
 * those controls go with acquisition, so nothing it reports is hidden in a
 * collapsed section.
 */
export function groupControls(controls: readonly CamParam[]): ControlSection[] {
  const byGroup = new Map<ControlGroup, CamParam[]>();
  for (const control of controls) {
    if (HIDDEN_CONTROLS.has(control.name)) continue;
    const group = control.group && GROUP_ORDER.includes(control.group) ? control.group : "acquisition";
    const list = byGroup.get(group) ?? [];
    list.push(control);
    byGroup.set(group, list);
  }
  return GROUP_ORDER.filter((group) => byGroup.has(group)).map((group) => ({ group, controls: byGroup.get(group)! }));
}

/**
 * "MJPEG · 960×640 · bin1 · live view · up to 30 fps". gphoto2 keeps today's
 * "preview cap" wording, since the body, not the driver, sets the live-view
 * rate. A framerate of 0 or less is unknown and left out.
 */
export function formatOptionLabel(format: CamFormat, driverId: string | null | undefined): string {
  const parts = [format.format, `${format.width}${TIMES}${format.height}`, `bin${format.bin}`];
  if (format.mode === "still") {
    parts.push("still");
  } else {
    parts.push("live view");
    if (format.framerate > 0) {
      const rate = withUnit(formatNumber(format.framerate, { decimals: 0 }), "fps");
      parts.push(driverId === "gphoto2" ? `preview cap ${rate}` : `up to ${rate}`);
    }
  }
  return parts.join(` ${MIDDOT} `);
}

/** Why a format cannot be chosen for live view (plan 6.1.4), or null. */
export function formatOptionReason(format: CamFormat): string | null {
  if (format.mode === "still") return STILL_ONLY_OPTION;
  if (format.previewable === false) return REASONS.notPreviewable;
  return null;
}

/** A connection id short enough for a 260 px header: the first 8 characters of a long one. */
export function shortConnectionId(id: string): string {
  return id.length > 12 ? `${id.slice(0, 8)}…` : id;
}

/** The driver's label from `/drivers`, else its id. */
export function driverLabel(drivers: DriverCapabilityReport | null | undefined, driverId: string | null | undefined): string | null {
  if (!driverId) return null;
  return drivers?.camera.find((entry) => entry.id === driverId)?.label ?? driverId;
}

/**
 * [Reconnect] (plan 6.1.4, S16): disconnect, then connect with the same
 * driver and index. Gated like any command; the duplicate block covers both
 * halves, since either one in flight means a reconnect is under way.
 */
export function canReconnect(ctx: CapabilityContext, driverId: string | null | undefined, busy: boolean): Capability {
  if (ctx.transport === null) return { ok: false, reason: REASONS.noTransport };
  if (!ctx.linkLive) return { ok: false, reason: linkReason(ctx) };
  if (!ctx.preferences.controlEnabled) return { ok: false, reason: REASONS.viewOnly };
  if (!driverId) return { ok: false, reason: DRIVER_UNKNOWN };
  if (busy) return { ok: false, reason: REASONS.duplicate };
  return { ok: true };
}

/** "Read from camera 12 s ago" (plan 6.1.4). */
export function readbackLine(readAt: number | null, now: number): string {
  return readAt === null ? "Not read from the camera yet" : `Read from camera ${formatAgo(Math.max(0, now - readAt))}`;
}
