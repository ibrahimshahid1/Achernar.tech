import { describe, expect, it } from "vitest";
import { CLOUD, REGION_IN, UNKNOWN } from "./layers";
import {
  BRUSH_MAX, brushToSlider, INITIAL_TOOLS, keyCommand, paintBlockReason, paintInfo, sliderToBrush, stepBrush, toolReducer,
} from "./tools";

describe("toolReducer", () => {
  it("starts on the region brush, so the region is drawn first", () => {
    expect(INITIAL_TOOLS.tool).toBe("brush");
    expect(paintInfo(INITIAL_TOOLS.paint)).toMatchObject({ layer: "region", value: REGION_IN });
  });

  it("switches tools and paints; choosing a paint while panning returns to the brush", () => {
    let state = toolReducer(INITIAL_TOOLS, { type: "tool", tool: "polygon" });
    state = toolReducer(state, { type: "paint", paint: "cloud" });
    expect(state).toMatchObject({ tool: "polygon", paint: "cloud" });
    state = toolReducer(toolReducer(state, { type: "tool", tool: "pan" }), { type: "paint", paint: "sky" });
    expect(state.tool).toBe("brush");
  });

  it("clamps brush size and opacity", () => {
    expect(toolReducer(INITIAL_TOOLS, { type: "brushSize", size: 0 }).brushSize).toBe(1);
    expect(toolReducer(INITIAL_TOOLS, { type: "brushSize", size: 9999 }).brushSize).toBe(BRUSH_MAX);
    expect(toolReducer(INITIAL_TOOLS, { type: "brushSize", size: Number.NaN }).brushSize).toBe(1);
    expect(toolReducer(INITIAL_TOOLS, { type: "opacity", value: 1.7 }).opacity).toBe(1);
    expect(toolReducer(INITIAL_TOOLS, { type: "opacity", value: -1 }).opacity).toBe(0);
  });

  it("steps the brush by at least one pixel and never past its limits", () => {
    expect(stepBrush(1, 1)).toBe(2);
    expect(stepBrush(2, -1)).toBe(1);
    expect(stepBrush(1, -1)).toBe(1);
    expect(stepBrush(100, 1)).toBe(125);
    expect(stepBrush(BRUSH_MAX, 1)).toBe(BRUSH_MAX);
  });

  it("maps the log brush slider both ways", () => {
    expect(sliderToBrush(0)).toBe(1);
    expect(sliderToBrush(100)).toBe(BRUSH_MAX);
    for (const size of [1, 8, 32, 400]) expect(Math.abs(sliderToBrush(brushToSlider(size)) - size) / size).toBeLessThan(0.07);
  });

  it("maps each paint to the layer and exact value it writes", () => {
    expect(paintInfo("cloud")).toMatchObject({ layer: "mask", value: CLOUD });
    expect(paintInfo("unknown")).toMatchObject({ layer: "mask", value: UNKNOWN });
    expect(paintInfo("region-out")).toMatchObject({ layer: "region", value: 0 });
  });
});

describe("paintBlockReason", () => {
  const context = { loaded: true, sealed: false, regionPixels: 0 };

  it("blocks class labels until a region exists, but never the eraser or region tools", () => {
    expect(paintBlockReason("sky", context)).toMatch(/region first/);
    expect(paintBlockReason("unknown", context)).toBeNull();
    expect(paintBlockReason("region-in", context)).toBeNull();
    expect(paintBlockReason("sky", { ...context, regionPixels: 10 })).toBeNull();
  });

  it("blocks everything on a sealed or missing sample", () => {
    expect(paintBlockReason("region-in", { ...context, sealed: true })).toMatch(/sealed/);
    expect(paintBlockReason("unknown", { ...context, loaded: false })).toMatch(/No sample/);
  });
});

describe("keyCommand", () => {
  it("maps shortcuts shown on the buttons", () => {
    expect(keyCommand({ key: "s" })).toEqual({ type: "paint", paint: "sky" });
    expect(keyCommand({ key: "C" })).toEqual({ type: "paint", paint: "cloud" });
    expect(keyCommand({ key: "x" })).toEqual({ type: "paint", paint: "contamination" });
    expect(keyCommand({ key: "u" })).toEqual({ type: "paint", paint: "unknown" });
    expect(keyCommand({ key: "r" })).toEqual({ type: "paint", paint: "region-in" });
    expect(keyCommand({ key: "o" })).toEqual({ type: "paint", paint: "region-out" });
    expect(keyCommand({ key: "l" })).toEqual({ type: "tool", tool: "lasso" });
    expect(keyCommand({ key: "]" })).toEqual({ type: "brushStep", direction: 1 });
    expect(keyCommand({ key: "1" })).toEqual({ type: "actual" });
    expect(keyCommand({ key: "Enter" })).toEqual({ type: "polygonClose" });
  });

  it("treats Cmd or Ctrl chords as undo, redo and save", () => {
    expect(keyCommand({ key: "z", metaKey: true })).toEqual({ type: "undo" });
    expect(keyCommand({ key: "Z", metaKey: true, shiftKey: true })).toEqual({ type: "redo" });
    expect(keyCommand({ key: "y", ctrlKey: true })).toEqual({ type: "redo" });
    expect(keyCommand({ key: "s", ctrlKey: true })).toEqual({ type: "save" });
    expect(keyCommand({ key: "c", metaKey: true })).toBeNull();
    expect(keyCommand({ key: "s", altKey: true })).toBeNull();
  });
});
