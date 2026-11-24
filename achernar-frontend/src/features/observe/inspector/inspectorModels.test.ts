import { describe, expect, it } from "vitest";
import type { CamFormat, CamParam } from "@/api/achernar";
import { buildCapabilityContext, REASONS } from "@/lib/capabilities";
import type { EquipmentState } from "@/types/achernar";
import {
  canReconnect,
  DRIVER_UNKNOWN,
  formatOptionLabel,
  formatOptionReason,
  groupControls,
  readbackLine,
  shortConnectionId,
} from "./cameraTabModel";
import { exposingLine, exposureComparison, formatBytes, shortSha, stopsError, temperatureText } from "./captureModel";
import { captureResult } from "./testFixtures";
import { reconnectPayload } from "./reconnect";

const plain = (text: string) => text.replace(/[\u00A0\u202F]/g, " ");
const fmt = (patch: Partial<CamFormat>): CamFormat => ({ index: 0, format: "MJPEG", width: 960, height: 640, bin: 1, framerate: 30, mode: "liveview", ...patch });
const ctl = (name: string, group?: CamParam["group"]): CamParam =>
  ({ name, group, kind: "number", read_only: false, min: 0, max: 1, step: 1, default: 0, current: 0, choices: [] });

describe("format options (plan 6.1.4)", () => {
  it("labels live-view formats with their rate", () => {
    expect(plain(formatOptionLabel(fmt({}), "zwo"))).toBe("MJPEG · 960×640 · bin1 · live view · up to 30 fps");
    expect(plain(formatOptionLabel(fmt({ format: "JPEG" }), "gphoto2"))).toBe("JPEG · 960×640 · bin1 · live view · preview cap 30 fps");
    expect(plain(formatOptionLabel(fmt({ framerate: -1, format: "Mono16", width: 1280, height: 960, bin: 2 }), "zwo"))).toBe("Mono16 · 1280×960 · bin2 · live view");
  });

  it("labels and refuses still and unpreviewable formats", () => {
    const still = fmt({ format: "CR3", width: 6000, height: 4000, framerate: 0, mode: "still" });
    expect(plain(formatOptionLabel(still, "gphoto2"))).toBe("CR3 · 6000×4000 · bin1 · still");
    expect(formatOptionReason(still)).toBe("Still only: one shutter actuation per frame");
    expect(formatOptionReason(fmt({ previewable: false }))).toBe("Not previewable");
    expect(formatOptionReason(fmt({}))).toBeNull();
  });
});

describe("groupControls", () => {
  it("orders acquisition, image, cooling, advanced; hides keep_images; ungrouped goes with acquisition", () => {
    const sections = groupControls([ctl("usb", "advanced"), ctl("target_temp", "cooling"), ctl("keep_images", "advanced"), ctl("offset", "image"), ctl("legacy")]);
    expect(sections.map((s) => [s.group, s.controls.map((c) => c.name)])).toEqual([
      ["acquisition", ["legacy"]],
      ["image", ["offset"]],
      ["cooling", ["target_temp"]],
      ["advanced", ["usb"]],
    ]);
  });
});

describe("header and readback words", () => {
  it("shortens long connection ids only", () => {
    expect(shortConnectionId("conn-1")).toBe("conn-1");
    expect(shortConnectionId("3f2a9c1e-7b44-4c1d-9e0a-5d6c7b8a9f01")).toBe("3f2a9c1e…");
  });

  it("says how long ago the controls were read", () => {
    expect(readbackLine(null, 0)).toBe("Not read from the camera yet");
    expect(plain(readbackLine(1000, 13_000))).toBe("Read from camera 12 s ago");
  });
});

describe("canReconnect", () => {
  const status = { connected: true, camera: { connected: true, connection_id: "c1", status: "error", cooling: false, temperature: null } } as EquipmentState;
  it("gates like a command and needs the driver", () => {
    expect(canReconnect(buildCapabilityContext({ status, transport: "direct" }), "gphoto2", false)).toEqual({ ok: true });
    expect(canReconnect(buildCapabilityContext({ status: undefined, transport: "direct" }), "gphoto2", false)).toEqual({ ok: false, reason: REASONS.noLink });
    expect(canReconnect(buildCapabilityContext({ status, transport: null }), "gphoto2", false)).toEqual({ ok: false, reason: REASONS.noTransport });
    expect(canReconnect(buildCapabilityContext({ status, transport: "direct", preferences: { controlEnabled: false } }), "gphoto2", false))
      .toEqual({ ok: false, reason: REASONS.viewOnly });
    expect(canReconnect(buildCapabilityContext({ status, transport: "direct" }), null, false)).toEqual({ ok: false, reason: DRIVER_UNKNOWN });
    expect(canReconnect(buildCapabilityContext({ status, transport: "direct" }), "gphoto2", true)).toEqual({ ok: false, reason: REASONS.duplicate });
  });

  it("connects with the same driver and index", () => {
    expect(reconnectPayload("gphoto2", 1)).toEqual({ equipment_type: "camera", driver: "gphoto2", index: 1 });
    expect(reconnectPayload("sim", null)).toEqual({ equipment_type: "camera", driver: "sim" });
  });
});

describe("capture words (plan 6.1.5)", () => {
  it("formats sizes, checksums and stops", () => {
    expect(plain(formatBytes(812))).toBe("812 B");
    expect(plain(formatBytes(24_100_000))).toBe("24.1 MB");
    expect(formatBytes(null)).toBe("—");
    expect(shortSha("9f2c4e1ab07d33c58e6f")).toBe("9f2c4e1ab07d…");
    expect(plain(stopsError(-0.58))).toBe("−0.58 stop");
    expect(plain(stopsError(0))).toBe("0.00 stop");
  });

  it("compares applied and requested exposure, and says a DSLR has no thermometer", () => {
    const meta = captureResult({ exposure: 1 / 30, requested_exposure: 0.05, exposure_error_stops: -0.58, shutter: "1/30" }).metadata;
    expect(plain(exposureComparison(meta))).toBe("Applied 1/30 s · asked 0.05 s · −0.58 stop");
    expect(temperatureText(meta)).toBe("missing: no sensor thermometer");
    expect(plain(temperatureText({ ...meta, temperature_state: "measured", temperature: -9.84 }))).toBe("−9.8 °C");
  });

  it("appends the end estimate to the exposing label", () => {
    const end = new Date(2026, 10, 23, 23, 44, 10).getTime();
    expect(plain(exposingLine("Exposing · est. 42 of 120 s", end))).toBe("Exposing · est. 42 of 120 s · ends ≈ 23:44:10 (estimate)");
    expect(exposingLine("Exposing", null)).toBe("Exposing");
  });
});
