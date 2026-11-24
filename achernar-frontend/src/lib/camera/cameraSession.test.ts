import { describe, expect, it } from "vitest";
import type { CameraDescriptor, CamFormat } from "../../api/achernar";
import type { EquipmentState } from "../../types/achernar";
import { defaultFormatIndex, rereadBlockedReason } from "./cameraSession";

const fmt = (index: number, mode: CamFormat["mode"]): CamFormat =>
  ({ index, format: "MJPEG", width: 960, height: 640, bin: 1, framerate: 30, mode }) as CamFormat;

function descriptor(patch: Partial<CameraDescriptor>): CameraDescriptor {
  return { streaming: false, active_format_index: null, formats: [fmt(0, "still"), fmt(1, "liveview")], ...patch } as CameraDescriptor;
}

describe("defaultFormatIndex (today's CameraControls rule)", () => {
  it("uses the active format while streaming", () => {
    expect(defaultFormatIndex(descriptor({ streaming: true, active_format_index: 0 }))).toBe(0);
  });
  it("prefers the first live-view format", () => {
    expect(defaultFormatIndex(descriptor({}))).toBe(1);
  });
  it("falls back to the first format, then 0", () => {
    expect(defaultFormatIndex(descriptor({ formats: [fmt(3, "still")] }))).toBe(3);
    expect(defaultFormatIndex(descriptor({ formats: [] }))).toBe(0);
  });
});

describe("rereadBlockedReason", () => {
  it("refuses during an exposure", () => {
    expect(rereadBlockedReason({ camera: { status: "exposing" } } as EquipmentState)).toBe("Not re-read during an exposure");
    expect(rereadBlockedReason({ camera: { status: "idle" } } as EquipmentState)).toBeNull();
    expect(rereadBlockedReason(undefined)).toBeNull();
  });
});
