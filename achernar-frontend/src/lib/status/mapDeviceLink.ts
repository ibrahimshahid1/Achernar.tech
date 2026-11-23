/*
 * Device link (redesign plan 4.1 Device link axis; 4.3 `device_health` and
 * `HardwareDeviceSelector` rows; S11).
 *
 * `device_health[kind]` keeps `status` "connected" / "disconnected" (D8). A
 * worker that declares a connection lost sets `connected: false`,
 * `state: "lost"` and the reason (daemon `hardware/health.rs` `lost()`); a
 * camera probe failure sets only `last_error`. Either is "Lost" only if this
 * page session saw the device connected; a loss from before the page opened
 * is history, shown as Off with its reason.
 */

import type { DeviceHealthEntry, LinkState } from "@/types/achernar";
import { epochMs, reasonText, withReason, type StatusView } from "./statusView";

export interface DeviceLossContext {
  /** The device was connected at some point in this page session. */
  wasConnected: boolean;
  /** What it was doing at the last fresh status ("moving", "exposing"), or `null`. */
  activeAs?: string | null;
  /** The device's display name for the Critical label ("Focuser"). */
  deviceLabel?: string;
}

function lost(reason: string | null, since: number | null, context: DeviceLossContext): StatusView {
  const active = context.activeAs?.trim();
  const base = { ...(since === null ? {} : { since }), action: "reconnect" as const };
  if (active) {
    const who = context.deviceLabel?.trim() || "Device";
    return { level: "critical", label: withReason(`${who} lost while ${active}`, reason), ...base };
  }
  return { level: "serious", label: withReason("Lost", reason), ...base };
}

/** A connected device's worker link state (§2.8). */
function connectedView(state: LinkState | null | undefined, reason: string | null): StatusView {
  if (state === "connecting") return { level: "active", label: "Connecting…" };
  if (state === "degraded") return { level: "caution", label: withReason("Degraded", reason) };
  return { level: "standby", label: "Connected" };
}

/** One `device_health` entry (plan 4.3, `device_health` row). The age comes from `last_checked_at`. */
export function mapDeviceHealth(entry: DeviceHealthEntry | null | undefined, context: DeviceLossContext): StatusView {
  if (!entry) return { level: "unknown", label: "Unknown" };
  const reason = reasonText(entry.last_error) ?? reasonText(entry.reason);
  if (entry.connected) return connectedView(entry.state, reason);
  const since = epochMs(entry.last_checked_at);
  const lossEvidence = entry.state === "lost" || reason !== null;
  if (lossEvidence && context.wasConnected) return lost(reason, since, context);
  if (entry.state === "connecting") return { level: "active", label: "Connecting…" };
  // Never seen connected here: the reason is history, kept as detail so it is not hidden.
  return reason === null
    ? { level: "off", label: "Disconnected" }
    : { level: "off", label: "Disconnected", detail: `last error: ${reason}`, ...(since === null ? {} : { since }) };
}

export interface DeviceLinkInput {
  /** A fresh daemon status is available. */
  online: boolean;
  /** The device block says `connected: true`. */
  connected: boolean;
  /** `deviceLinkState(device, health)` from `hardwareDeviceSelection.ts`. */
  state: LinkState | null;
  health?: DeviceHealthEntry | null;
}

/**
 * The selector heading (plan 4.3, `HardwareDeviceSelector` row). Today's
 * `connectionHeading` says Unknown / Lost / Connected / Degraded / Connecting
 * / Not connected; "Not connected" becomes Off "Disconnected".
 */
export function mapDeviceLink(input: DeviceLinkInput, context: DeviceLossContext): StatusView {
  if (!input.online) return { level: "unknown", label: "Unknown" };
  const reason = reasonText(input.health?.last_error) ?? reasonText(input.health?.reason);
  if (input.state === "lost") {
    if (context.wasConnected) return lost(reason, epochMs(input.health?.last_checked_at), context);
    return mapDeviceHealth(input.health ?? { connected: false, state: "lost" }, context);
  }
  if (input.connected) return connectedView(input.state, reason);
  if (input.state === "connecting") return { level: "active", label: "Connecting…" };
  if (input.health) return mapDeviceHealth(input.health, context);
  return { level: "off", label: "Disconnected" };
}
