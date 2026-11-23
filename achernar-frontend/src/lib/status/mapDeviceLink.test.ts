import { describe, expect, it } from "vitest";
import type { DeviceHealthEntry } from "@/types/achernar";
import { mapDeviceHealth, mapDeviceLink, type DeviceLinkInput, type DeviceLossContext } from "./mapDeviceLink";
import { chip } from "./testing";

const CHECKED = "2026-11-23T03:42:10.000Z";
const NOW = Date.parse(CHECKED) + 12_000;

const health = (patch: Partial<DeviceHealthEntry>): DeviceHealthEntry => ({
  connected: false,
  status: "disconnected",
  connection_id: null,
  last_checked_at: CHECKED,
  last_error: null,
  ...patch,
});

const SEEN: DeviceLossContext = { wasConnected: true };
const UNSEEN: DeviceLossContext = { wasConnected: false };
const MOVING: DeviceLossContext = { wasConnected: true, activeAs: "moving", deviceLabel: "Focuser" };

describe("device_health (plan 4.3, device_health row; S11)", () => {
  it.each<[string, DeviceHealthEntry | null, DeviceLossContext, string, string]>([
    ["lost after a connection this session", health({ last_error: "timed out" }), SEEN, "serious", "Lost: timed out · 12 s"],
    ["worker-declared lost", health({ state: "lost", reason: "timed out", last_error: "timed out" }), SEEN, "serious", "Lost: timed out · 12 s"],
    ["lost while active is critical (S11)", health({ last_error: "timed out" }), MOVING, "critical", "Focuser lost while moving: timed out · 12 s"],
    ["lost before this page session is Off", health({ last_error: "timed out" }), UNSEEN, "off", "Disconnected · last error: timed out · 12 s"],
    ["disconnected, no error", health({}), SEEN, "off", "Disconnected"],
    ["disconnected, never seen", health({}), UNSEEN, "off", "Disconnected"],
    ["connected, worker ready", health({ connected: true, status: "connected", state: "ready" }), SEEN, "standby", "Connected"],
    ["connected, no worker state (camera)", health({ connected: true, status: "connected" }), SEEN, "standby", "Connected"],
    ["connected, degraded", health({ connected: true, status: "connected", state: "degraded", last_error: "poll late" }), SEEN, "caution", "Degraded: poll late"],
    ["connected, connecting", health({ connected: true, status: "connected", state: "connecting" }), SEEN, "active", "Connecting…"],
    ["not reported", null, SEEN, "unknown", "Unknown"],
  ])("%s", (_name, entry, context, level, text) => {
    expect(chip(mapDeviceHealth(entry, context), NOW)).toEqual([level, text]);
  });

  it("offers Reconnect on a loss", () => {
    expect(mapDeviceHealth(health({ last_error: "timed out" }), SEEN).action).toBe("reconnect");
    expect(mapDeviceHealth(health({ last_error: "timed out" }), UNSEEN).action).toBeUndefined();
  });
});

describe("legacy selector link (plan 4.3, HardwareDeviceSelector row)", () => {
  it.each<[string, DeviceLinkInput, DeviceLossContext, string, string]>([
    ["Connected", { online: true, connected: true, state: "ready" }, SEEN, "standby", "Connected"],
    ["Connected, no link state", { online: true, connected: true, state: null }, SEEN, "standby", "Connected"],
    ["Not connected", { online: true, connected: false, state: null }, UNSEEN, "off", "Disconnected"],
    ["Not connected, worker disconnected", { online: true, connected: false, state: "disconnected" }, UNSEEN, "off", "Disconnected"],
    ["Unknown: no fresh status", { online: false, connected: false, state: null }, SEEN, "unknown", "Unknown"],
    ["Degraded (code drift)", { online: true, connected: true, state: "degraded", health: health({ connected: true, last_error: "poll late" }) }, SEEN, "caution", "Degraded: poll late"],
    ["Connecting (code drift)", { online: true, connected: false, state: "connecting" }, UNSEEN, "active", "Connecting…"],
    [
      "Lost, seen this session (code drift)",
      { online: true, connected: false, state: "lost", health: health({ state: "lost", last_error: "timed out" }) },
      SEEN,
      "serious",
      "Lost: timed out · 12 s",
    ],
    [
      "Lost before this page session",
      { online: true, connected: false, state: "lost", health: health({ state: "lost", last_error: "timed out" }) },
      UNSEEN,
      "off",
      "Disconnected · last error: timed out · 12 s",
    ],
  ])("%s", (_name, input, context, level, text) => {
    expect(chip(mapDeviceLink(input, context), NOW)).toEqual([level, text]);
  });
});
