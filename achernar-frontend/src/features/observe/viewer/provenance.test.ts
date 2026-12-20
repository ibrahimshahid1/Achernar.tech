import { describe, expect, it } from "vitest";
import type { CamParam } from "@/api/achernar";
import { formatCursor } from "./hudStore";
import { focusProvenance, liveStretchOf, previewFileName, provenanceText, type ProvenanceInput } from "./provenance";

const base: ProvenanceInput = {
  transport: "socket",
  encoding: "JPEG",
  width: 960,
  height: 640,
  fps: 29.1,
  displayedFps: 29,
  stretch: "off",
  renderer: "webgl2",
  liveStretch: null,
  simulated: false,
};

describe("provenance (plan 6.1.2 HUD)", () => {
  it("names the live socket, encoding, size, fresh fps and stretch", () => {
    expect(provenanceText(base)).toBe("LIVE VIEW · camera JPEG 8-bit · 960×640 · 29.1 fps · stretch: Off");
  });

  it("distinguishes daemon-rendered Mono16 from camera JPEG", () => {
    expect(provenanceText({ ...base, mono16: true })).toContain("Mono16 → asinh JPEG 8-bit");
  });

  it("names relay snapshots and SIMULATOR", () => {
    expect(provenanceText({ ...base, transport: "relay", fps: 1.3, displayedFps: 1.3, simulated: true })).toBe(
      "RELAY SNAPSHOT ~1.3 Hz · camera JPEG 8-bit · 960×640 · 1.3 fps · stretch: Off · SIMULATOR",
    );
  });

  it("says when the display falls behind, and when stretch is unavailable", () => {
    const text = provenanceText({ ...base, displayedFps: 14, renderer: "canvas2d" });
    expect(text).toContain("displaying 14 of 29 fps");
    expect(text).toContain("Basic renderer: stretch unavailable");
    expect(text).not.toContain("stretch:");
  });

  it("shows Boost as display only, and the daemon's live stretch when readable", () => {
    const controls = [{ name: "live_stretch", current: 1 } as CamParam];
    expect(provenanceText({ ...base, stretch: "boost", liveStretch: liveStretchOf(controls) })).toContain(
      "stretch: Boost (display only) · daemon live stretch: on",
    );
    expect(liveStretchOf([])).toBeNull();
  });

  it("Focus mode's provenance", () => {
    expect(focusProvenance("JPEG", 960, 640)).toBe("Preview JPEG 960×640 · display-referred · not measured");
  });

  it("names the saved preview by its UTC time", () => {
    expect(previewFileName(Date.UTC(2026, 10, 24, 5, 12, 30))).toBe("achernar-preview-20261124T051230Z.jpg");
  });

  it("formats the cursor readout as display values", () => {
    expect(formatCursor({ x: 412, y: 233, rgb: [18, 21, 30] })).toBe("412, 233 · RGB 18 21 30 (display)");
    expect(formatCursor(null)).toBe("—");
  });
});
