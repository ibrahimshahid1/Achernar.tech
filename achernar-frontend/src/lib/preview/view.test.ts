import { describe, expect, it } from "vitest";
import {
  clampView,
  deviceZoom,
  fitView,
  formatZoom,
  nearestSampling,
  panBy,
  relayout,
  screenToImage,
  stepZoom,
  toActual,
  toFit,
  toggleFitActual,
  toLoupe,
  toStep,
  wheelFactor,
  zoomAbout,
  zoomTo,
  type ViewContext,
} from "./view";

const image = { width: 960, height: 640 };
const ctx = (dpr = 1, well = { width: 824, height: 550 }): ViewContext => ({ image, well, dpr });

describe("view math (plan 6.1.2)", () => {
  it("fits the frame contained and centred", () => {
    const view = fitView(image, { width: 824, height: 550 });
    expect(view.scale).toBeCloseTo(824 / 960, 6);
    expect(view.x).toBeCloseTo(0, 6);
    expect(view.y).toBeCloseTo((550 - 640 * view.scale) / 2, 6);
  });

  it("100% is one image pixel per device pixel, so scale = 1 / dpr", () => {
    const state = toActual(toFit(ctx(2)), ctx(2));
    expect(state.view.scale).toBeCloseTo(0.5, 6);
    expect(deviceZoom(state.view, 2)).toBeCloseTo(1, 6);
    expect(state.fit).toBe(false);
  });

  it("zooms about a point, keeping the image point under it", () => {
    const view = { scale: 1, x: 10, y: 20 };
    const before = screenToImage(view, 300, 200);
    const after = screenToImage(zoomAbout(view, 3, 300, 200), 300, 200);
    expect(after.x).toBeCloseTo(before.x, 6);
    expect(after.y).toBeCloseTo(before.y, 6);
  });

  it("steps through 25, 50, 100, 200, 400 and 800%", () => {
    expect(stepZoom(0.86, 1)).toBe(1);
    expect(stepZoom(1, 1)).toBe(2);
    expect(stepZoom(8, 1)).toBe(8);
    expect(stepZoom(1, -1)).toBe(0.5);
    expect(stepZoom(0.25, -1)).toBe(0.25);
    expect(stepZoom(0.3, -1)).toBe(0.25);
  });

  it("+ and − step from the current zoom and end Fit", () => {
    const fit = toFit(ctx());
    const zoomed = toStep(fit, 1, ctx());
    expect(deviceZoom(zoomed.view, 1)).toBeCloseTo(1, 6);
    expect(zoomed.fit).toBe(false);
    expect(deviceZoom(toStep(zoomed, 1, ctx()).view, 1)).toBeCloseTo(2, 6);
  });

  it("clamps zoom to 800% and to the smaller of Fit and 25%", () => {
    expect(deviceZoom(zoomTo(toFit(ctx()), 50, ctx()).view, 1)).toBeCloseTo(8, 6);
    expect(deviceZoom(zoomTo(toFit(ctx()), 0.01, ctx()).view, 1)).toBeCloseTo(0.25, 6);
    const tiny = ctx(1, { width: 100, height: 60 });
    const fitZoom = deviceZoom(fitView(image, tiny.well), 1);
    expect(deviceZoom(zoomTo(toFit(tiny), 0.01, tiny).view, 1)).toBeCloseTo(fitZoom, 6);
  });

  it("Fit is sticky: a resize refits; a manual view keeps its scale", () => {
    const fit = toFit(ctx());
    const resized = relayout(fit, ctx(1, { width: 1200, height: 800 }));
    expect(resized.fit).toBe(true);
    expect(resized.view.scale).toBeCloseTo(1200 / 960, 6);

    const manual = toActual(fit, ctx());
    const kept = relayout(manual, ctx(1, { width: 1200, height: 800 }));
    expect(kept.fit).toBe(false);
    expect(kept.view.scale).toBeCloseTo(1, 6);
  });

  it("a pan ends Fit and keeps the frame on screen", () => {
    const actual = toActual(toFit(ctx()), ctx());
    const panned = panBy(actual, 5000, 5000, ctx());
    expect(panned.fit).toBe(false);
    expect(panned.view.x).toBe(0);
    expect(panned.view.y).toBe(0);
    const other = panBy(actual, -5000, -5000, ctx());
    expect(other.view.x).toBe(824 - 960);
    expect(other.view.y).toBe(550 - 640);
  });

  it("a frame smaller than the well stays inside it", () => {
    const view = clampView({ scale: 0.25, x: -100, y: 9999 }, image, { width: 824, height: 550 });
    expect(view.x).toBe(0);
    expect(view.y).toBe(550 - 160);
  });

  it("double-click toggles Fit ↔ 100%", () => {
    const fit = toFit(ctx());
    const actual = toggleFitActual(fit, ctx(), { x: 100, y: 100 });
    expect(deviceZoom(actual.view, 1)).toBeCloseTo(1, 6);
    expect(toggleFitActual(actual, ctx()).fit).toBe(true);
    // From another manual zoom it goes to 100% first.
    const twice = toStep(actual, 1, ctx());
    expect(deviceZoom(toggleFitActual(twice, ctx()).view, 1)).toBeCloseTo(1, 6);
  });

  it("the loupe centres a 200% or 400% zoom on the pinned point or the centre", () => {
    const centred = toLoupe(4, ctx());
    expect(deviceZoom(centred.view, 1)).toBeCloseTo(4, 6);
    expect(screenToImage(centred.view, 412, 275).x).toBeCloseTo(480, 6);
    const pinned = toLoupe(2, ctx(), { x: 300, y: 200 });
    const p = screenToImage(pinned.view, 412, 275);
    expect(p.x).toBeCloseTo(300, 6);
    expect(p.y).toBeCloseTo(200, 6);
  });

  it("labels 100% as 1:1 and samples nearest at 100% and above", () => {
    expect(formatZoom(1)).toBe("100% (1:1)");
    expect(formatZoom(1.333)).toBe("133%");
    expect(formatZoom(0.0625)).toBe("6.3%");
    expect(nearestSampling(1)).toBe(true);
    expect(nearestSampling(0.86)).toBe(false);
  });

  it("wheel zooms in on negative deltas and caps one event's effect", () => {
    expect(wheelFactor(-100, 0)).toBeGreaterThan(1);
    expect(wheelFactor(100, 0)).toBeLessThan(1);
    expect(wheelFactor(100000, 0)).toBeCloseTo(Math.exp(-0.8), 6);
    expect(wheelFactor(-3, 1)).toBeCloseTo(wheelFactor(-48, 0), 6);
  });
});
