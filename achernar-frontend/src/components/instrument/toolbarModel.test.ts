import { describe, expect, it } from "vitest";
import { fitToolbarItems } from "./toolbarModel";

const opts = { gap: 4, moreWidth: 28 };

describe("fitToolbarItems", () => {
  it("keeps everything when it fits", () => {
    expect(fitToolbarItems([80, 80, 80], [false, false, false], 248, opts)).toEqual([true, true, true]);
  });

  it("keeps everything before measurement", () => {
    expect(fitToolbarItems([80, 80], [false, false], 0, opts)).toEqual([true, true]);
  });

  it("overflows from the end, reserving room for the More trigger", () => {
    // 28 (More) + 84 + 84 = 196 fits in 200; a third item would not.
    expect(fitToolbarItems([80, 80, 80, 80], [false, false, false, false], 200, opts)).toEqual([true, true, false, false]);
  });

  it("always keeps pinned items, even at the end", () => {
    expect(fitToolbarItems([80, 80, 80, 80], [false, false, false, true], 200, opts)).toEqual([true, false, false, true]);
  });

  it("keeps order: stops at the first item that does not fit", () => {
    // The small last item would fit after the big one is skipped, but items overflow from the end.
    expect(fitToolbarItems([80, 200, 20], [false, false, false], 150, opts)).toEqual([true, false, false]);
  });

  it("handles no items", () => {
    expect(fitToolbarItems([], [], 100, opts)).toEqual([]);
  });
});
