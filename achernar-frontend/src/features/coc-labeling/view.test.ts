import { describe, expect, it } from "vitest";
import { blankLayers, CLOUD, REGION_IN, SKY } from "./layers";
import { composeOverlay, LABEL_ALPHA, OUTSIDE_ALPHA, parseCssColor, type OverlayPalette } from "./overlay";
import { countStates, nextRemaining, sampleStatus, shortIndex } from "./sampleStatus";
import type { SampleSummary } from "./api";
import { fitView, formatZoom, imageToScreen, screenToImage, stepZoom, zoomAbout } from "./view";

describe("view", () => {
  it("fits the native image centred in the viewport", () => {
    const view = fitView(1620, 1080, 1000, 800, 0);
    expect(view.scale).toBeCloseTo(1000 / 1620);
    expect(view.x).toBeCloseTo(0);
    expect(view.y).toBeCloseTo((800 - 1080 * view.scale) / 2);
  });

  it("keeps the image point under the cursor fixed while zooming", () => {
    const view = { scale: 0.5, x: 40, y: 10 };
    const before = screenToImage(view, 300, 200);
    const zoomed = zoomAbout(view, 3, 300, 200);
    const after = screenToImage(zoomed, 300, 200);
    expect(after.x).toBeCloseTo(before.x);
    expect(after.y).toBeCloseTo(before.y);
    const back = imageToScreen(zoomed, before.x, before.y);
    expect(back.x).toBeCloseTo(300);
  });

  it("steps through fixed zoom levels", () => {
    expect(stepZoom(0.62, 1)).toBe(1);
    expect(stepZoom(1, 1)).toBe(2);
    expect(stepZoom(1, -1)).toBe(0.5);
    expect(stepZoom(0.1, -1)).toBe(0.25);
    expect(formatZoom(1)).toBe("100%");
    expect(formatZoom(0.054)).toBe("5.4%");
  });
});

describe("overlay", () => {
  const palette: OverlayPalette = {
    sky: [1, 2, 3], cloud: [4, 5, 6], contamination: [7, 8, 9], outside: [10, 11, 12],
    violation: [13, 14, 15], ink: [0, 0, 0], well: [0, 0, 0],
  };

  it("parses token colours", () => {
    expect(parseCssColor("#4084E7")).toEqual([0x40, 0x84, 0xe7]);
    expect(parseCssColor(" #abc ")).toEqual([0xaa, 0xbb, 0xcc]);
    expect(parseCssColor("rgb(0 0 0 / 0.78)")).toEqual([0, 0, 0]);
    expect(parseCssColor("rgb(12, 34, 56)")).toEqual([12, 34, 56]);
    expect(parseCssColor("oklch(0.5 0.1 200)")).toBeNull();
  });

  it("dims outside the region, colours labels and marks labels outside the region", () => {
    const layers = blankLayers(4, 1);
    layers.region.set([0, 0, REGION_IN, REGION_IN]);
    layers.mask.set([255, CLOUD, SKY, 255]);
    const out = new Uint8ClampedArray(16);
    composeOverlay(layers, palette, { x0: 0, y0: 0, x1: 4, y1: 1 }, out);
    expect(Array.from(out)).toEqual([10, 11, 12, OUTSIDE_ALPHA, 13, 14, 15, LABEL_ALPHA, 1, 2, 3, LABEL_ALPHA, 0, 0, 0, 0]);
  });
});

describe("sample list status", () => {
  const sample = (over: Partial<SampleSummary>): SampleSummary => ({
    sample_id: "review-003-abc", filename: "IMG.CR3", width: 4, height: 2, lens_model: null, focal_length_mm: null,
    exposure_seconds: null, iso: null, state: "remaining", sealed_files_intact: null,
    review: { approved: false, disposition: "pending", reviewed_by: null, reason: null },
    progress: { labelled_pixels: 0, region_pixels: 0 }, ...over,
  });

  it("names sealed, rejected, draft and untouched records", () => {
    expect(sampleStatus(sample({ state: "reviewed", sealed_files_intact: true })).label).toBe("Sealed");
    expect(sampleStatus(sample({ state: "reviewed", sealed_files_intact: false })).kind).toBe("caution");
    expect(sampleStatus(sample({ state: "rejected", sealed_files_intact: true }))).toEqual({ kind: "rejected", label: "Rejected" });
    expect(sampleStatus(sample({ progress: { labelled_pixels: 0, region_pixels: 5 } })).label).toBe("Draft saved");
    expect(sampleStatus(sample({})).label).toBe("Not started");
    expect(shortIndex("review-003-abc")).toBe("003");
  });

  it("finds the next remaining record, wrapping around", () => {
    const list = [sample({ sample_id: "a", state: "reviewed" }), sample({ sample_id: "b" }), sample({ sample_id: "c", state: "rejected" }),
      sample({ sample_id: "d" })];
    expect(nextRemaining(list, null)).toBe("b");
    expect(nextRemaining(list, "b")).toBe("d");
    expect(nextRemaining(list, "d")).toBe("b");
    expect(countStates(list)).toEqual({ remaining: 2, reviewed: 1, rejected: 1 });
    expect(nextRemaining([sample({ sample_id: "x", state: "reviewed" })], "x")).toBeNull();
  });
});
