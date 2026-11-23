import { describe, expect, it } from "vitest";
import { LabelEditor } from "./editor";
import { blankLayers, CLOUD, REGION_IN, REGION_OUT, SKY, UNKNOWN, type Rect } from "./layers";

function editor(width = 8, height = 6, limits?: { bytes?: number; steps?: number }) {
  const { mask, region } = blankLayers(width, height);
  return new LabelEditor(width, height, mask, region, limits);
}

const square = (x0: number, y0: number, x1: number, y1: number) =>
  [{ x: x0, y: y0 }, { x: x1, y: y0 }, { x: x1, y: y1 }, { x: x0, y: y1 }];

describe("LabelEditor", () => {
  it("records a brush stroke as one undo step and restores exact bytes", () => {
    const e = editor();
    const before = e.layers.region.slice();
    e.beginStroke("region", REGION_IN, { x: 1.5, y: 1.5 }, 1, "Add to region brush");
    e.extendStroke({ x: 6.5, y: 1.5 });
    expect(e.endStroke()).toEqual({ changed: true, blocked: 0 });
    const after = e.layers.region.slice();
    expect(e.stats().regionPixels).toBe(6);
    expect(e.undo()?.label).toBe("Add to region brush");
    expect(e.layers.region).toEqual(before);
    expect(e.redo()).not.toBeNull();
    expect(e.layers.region).toEqual(after);
  });

  it("does not record a stroke that changed nothing", () => {
    const e = editor();
    e.beginStroke("mask", UNKNOWN, { x: 2, y: 2 }, 3, "Unknown brush");
    expect(e.endStroke()).toEqual({ changed: false, blocked: 0 });
    expect(e.canUndo).toBe(false);
    expect(e.isDirty).toBe(false);
  });

  it("blocks class labels outside the region and says so", () => {
    const e = editor();
    e.polygon("region", REGION_IN, square(0, 0, 4, 6), "Add to region polygon");
    const outcome = e.polygon("mask", SKY, square(0, 0, 8, 6), "Sky polygon");
    expect(outcome.changed).toBe(true);
    expect(outcome.blocked).toBe(24);
    expect(e.stats()).toMatchObject({ regionPixels: 24, sky: 24, outside: 0 });
  });

  it("flags labels left outside after the region shrinks, and clears them on request", () => {
    const e = editor();
    e.polygon("region", REGION_IN, square(0, 0, 8, 6), "region");
    e.polygon("mask", CLOUD, square(0, 0, 8, 6), "cloud");
    e.polygon("region", REGION_OUT, square(4, 0, 8, 6), "remove");
    expect(e.stats().outside).toBe(24);
    expect(e.clearOutside().changed).toBe(true);
    expect(e.stats()).toMatchObject({ outside: 0, cloud: 24 });
    e.undo();
    expect(e.stats().outside).toBe(24);
  });

  it("tracks unsaved changes across save, undo and redo", () => {
    const e = editor();
    expect(e.isDirty).toBe(false);
    e.polygon("region", REGION_IN, square(0, 0, 2, 2), "a");
    expect(e.isDirty).toBe(true);
    e.markSaved();
    expect(e.isDirty).toBe(false);
    e.undo();
    expect(e.isDirty).toBe(true);
    e.redo();
    expect(e.isDirty).toBe(false);
    // A save made from an older snapshot leaves later edits unsaved.
    const snapshot = e.snapshot();
    e.polygon("region", REGION_IN, square(4, 4, 6, 6), "b");
    e.markSaved(snapshot.stateId);
    expect(e.isDirty).toBe(true);
  });

  it("drops redo history after a new edit", () => {
    const e = editor();
    e.polygon("region", REGION_IN, square(0, 0, 2, 2), "a");
    e.undo();
    e.polygon("region", REGION_IN, square(4, 4, 6, 6), "b");
    expect(e.canRedo).toBe(false);
    expect(e.historyDepth.undo).toBe(1);
  });

  it("evicts the oldest steps beyond the limit and still undoes the rest", () => {
    const e = editor(8, 6, { steps: 2 });
    e.polygon("region", REGION_IN, square(0, 0, 2, 2), "a");
    e.markSaved();
    e.polygon("region", REGION_IN, square(2, 0, 4, 2), "b");
    e.polygon("region", REGION_IN, square(4, 0, 6, 2), "c");
    expect(e.historyDepth.undo).toBe(2);
    expect(e.undo()?.label).toBe("c");
    expect(e.undo()?.label).toBe("b");
    expect(e.canUndo).toBe(false);
    expect(e.isDirty).toBe(false); // back at the saved state
    expect(e.stats().regionPixels).toBe(4);
  });

  it("cancels a stroke in progress without leaving pixels or history", () => {
    const e = editor();
    e.beginStroke("region", REGION_IN, { x: 1, y: 1 }, 3, "brush");
    e.extendStroke({ x: 6, y: 4 });
    e.cancelStroke();
    expect(e.stats().regionPixels).toBe(0);
    expect(e.canUndo).toBe(false);
  });

  it("notifies pixel listeners with changed rectangles and commit listeners per step", () => {
    const e = editor();
    const rects: Rect[] = [];
    let commits = 0;
    e.onPixels((r) => rects.push(r));
    e.subscribe(() => commits++);
    e.beginStroke("region", REGION_IN, { x: 1.5, y: 1.5 }, 1, "brush");
    e.extendStroke({ x: 3.5, y: 1.5 });
    expect(commits).toBe(0);
    e.endStroke();
    expect(commits).toBe(1);
    expect(rects[0]).toEqual({ x0: 1, y0: 1, x1: 2, y1: 2 });
    expect(rects.some((r) => r.x1 === 4)).toBe(true);
    const version = e.getVersion();
    e.undo();
    expect(e.getVersion()).toBe(version + 1);
  });

  it("takes snapshot copies that later edits do not change", () => {
    const e = editor();
    const snap = e.snapshot();
    e.polygon("region", REGION_IN, square(0, 0, 8, 6), "all");
    expect(snap.region.every((v) => v === 0)).toBe(true);
  });

  it("rejects layers of the wrong size", () => {
    expect(() => new LabelEditor(4, 4, new Uint8Array(15), new Uint8Array(16))).toThrow(/does not match 4x4/);
  });
});
