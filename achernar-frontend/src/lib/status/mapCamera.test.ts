import { describe, expect, it } from "vitest";
import type { CameraDescriptor } from "@/api/achernar";
import {
  cameraActivityFromDescriptor,
  cameraActivityFromStatus,
  mapCameraActivity,
  mapCameraDevice,
  mapLiveViewFlag,
  mapSimulator,
  type CameraActivityInput,
  type StatusCamera,
} from "./mapCamera";
import { chip } from "./testing";

const LIVE_ID = "conn-7";

describe("camera activity (plan 4.3, camera status / activity row)", () => {
  it.each<[string, CameraActivityInput, number | null, string, string]>([
    ["disconnected", { activity: "disconnected" }, null, "off", "Disconnected"],
    ["connecting", { activity: "connecting" }, null, "active", "Connecting…"],
    ["idle", { activity: "idle", connection_id: LIVE_ID }, null, "standby", "Idle"],
    ["streaming", { activity: "streaming", connection_id: LIVE_ID }, null, "active", "Live view"],
    ["exposing, duration known", { activity: "exposing", progress: 0.35 }, 120, "active", "Exposing · est. 42 of 120 s"],
    ["exposing, S4 long exposure", { activity: "exposing", progress: 0.3 }, 300, "active", "Exposing · est. 90 of 300 s"],
    ["exposing, duration unknown", { activity: "exposing", progress: 0.3 }, null, "active", "Exposing · est. 30 %"],
    ["exposing, no progress", { activity: "exposing", progress: null }, 120, "active", "Exposing"],
    ["downloading (reserved)", { activity: "downloading" }, null, "active", "Downloading"],
    ["processing", { activity: "processing" }, null, "active", "Processing frame"],
    ["disconnecting", { activity: "disconnecting" }, null, "active", "Disconnecting…"],
    ["error without a connection", { activity: "error", connection_id: null, last_error: "USB reset" }, null, "serious", "Error: USB reset"],
    ["error without a reason", { activity: "error", connection_id: null, last_error: null }, null, "serious", "Camera error"],
    [
      "error with a live connection id",
      { activity: "error", connection_id: LIVE_ID, last_error: "capture outcome unknown" },
      null,
      "serious",
      "Stream state uncertain: reconnect required · capture outcome unknown",
    ],
    ["missing", { activity: undefined }, null, "unknown", "Camera state unknown"],
  ])("%s", (_name, input, exposureSeconds, level, text) => {
    expect(chip(mapCameraActivity(input, { exposureSeconds }))).toEqual([level, text]);
  });

  it("offers Reconnect only for the reconnect-required case", () => {
    expect(mapCameraActivity({ activity: "error", connection_id: LIVE_ID }).action).toBe("reconnect");
    expect(mapCameraActivity({ activity: "error", connection_id: null }).action).toBeUndefined();
  });

  it("reads /status progress and descriptor exposure_progress alike", () => {
    const status = { connected: true, connection_id: LIVE_ID, status: "exposing", progress: 0.5, last_error: null, cooling: false, temperature: null } as StatusCamera;
    const descriptor = { activity: "exposing", connection_id: LIVE_ID, last_error: null, exposure_progress: 0.5 } as CameraDescriptor;
    expect(cameraActivityFromStatus(status)).toEqual(cameraActivityFromDescriptor(descriptor));
  });
});

describe("camera device row (plan 4.3, EquipmentCardModel nominal / warning / offline rows)", () => {
  const camera = (patch: Partial<StatusCamera>): StatusCamera => ({
    connected: true,
    connection_id: LIVE_ID,
    cooling: false,
    temperature: null,
    status: "idle",
    ...patch,
  });

  it.each<[string, StatusCamera | null, boolean, string, string]>([
    ["nominal: connected and idle", camera({}), false, "standby", "Connected · idle"],
    ["connected, activity missing", camera({ status: undefined }), false, "standby", "Connected"],
    ["connected and exposing shows its activity", camera({ status: "exposing" }), false, "active", "Exposing"],
    ["warning: camera error", camera({ status: "error", connection_id: null, last_error: "timed out" }), false, "serious", "Camera error · timed out"],
    ["warning with a live connection id", camera({ status: "error", last_error: "timed out" }), false, "serious", "Stream state uncertain: reconnect required · timed out"],
    ["offline: block says not connected", camera({ connected: false }), false, "off", "Disconnected"],
    ["offline: absent after a connection", null, true, "off", "Disconnected"],
    ["offline: never connected", null, false, "not-configured", "Not configured"],
  ])("%s", (_name, input, wasConnected, level, text) => {
    expect(chip(mapCameraDevice(input, { wasConnected }))).toEqual([level, text]);
  });
});

describe("camera streaming flag (plan 4.3, camera.streaming row)", () => {
  it.each<[boolean | null | undefined, string, string]>([
    [true, "active", "Live view on"],
    [false, "off", "Live view off"],
    [null, "unknown", "Live view state unknown"],
    [undefined, "unknown", "Live view state unknown"],
  ])("streaming=%s", (streaming, level, text) => {
    expect(chip(mapLiveViewFlag(streaming))).toEqual([level, text]);
  });
});

describe("simulator chip (plan 4.2 rule 5, S10)", () => {
  it.each<[string | null | undefined, [string, string] | null]>([
    ["sim", ["caution", "Simulator"]],
    ["gphoto2", null],
    ["svb", null],
    [null, null],
    [undefined, null],
  ])("driver_id=%s", (driverId, expected) => {
    const view = mapSimulator(driverId);
    expect(view === null ? null : chip(view)).toEqual(expected);
  });
});
