import { describe, expect, it, vi } from "vitest";
import { toGapAware } from "@/components/instrument/timeSeriesModel";
import { createHistory, DEFAULT_HISTORY_CAPACITY } from "./history";

const rows = (data: ReturnType<ReturnType<typeof createHistory>["read"]>) =>
  data.map((column) => Array.from(column as ArrayLike<number>));

describe("history ring buffer", () => {
  it("holds an hour at 1 Hz by default", () => {
    expect(createHistory(["hfr"]).capacity).toBe(DEFAULT_HISTORY_CAPACITY);
    expect(DEFAULT_HISTORY_CAPACITY).toBe(3600);
  });

  it("records null, undefined, missing and non-finite samples as explicit gaps", () => {
    const h = createHistory(["hfr", "stars"]);
    h.push(100, { hfr: 2.1, stars: 14 });
    h.push(101, { hfr: null, stars: 0 });
    h.push(102, { hfr: Number.NaN });
    h.push(103, { hfr: Number.POSITIVE_INFINITY, stars: undefined });
    h.pushGap(104);
    const [t, hfr, stars] = rows(h.read());
    expect(t).toEqual([100, 101, 102, 103, 104]);
    expect(hfr.map((v) => (Number.isNaN(v) ? null : v))).toEqual([2.1, null, null, null, null]);
    // A real 0 stays 0; only absence is a gap.
    expect(stars.map((v) => (Number.isNaN(v) ? null : v))).toEqual([14, 0, null, null, null]);
  });

  it("feeds TimeSeries with gaps uPlot will not join across", () => {
    const h = createHistory(["hfr"]);
    h.push(1, { hfr: 2 });
    h.push(2, { hfr: null });
    h.push(3, { hfr: 2.4 });
    expect(toGapAware(h.read(), 1)).toEqual([[1, 2, 3], [2, null, 2.4]]);
  });

  it("overwrites the oldest rows and reads in chronological order across the wrap", () => {
    const h = createHistory(["v"], { capacity: 4 });
    for (let t = 1; t <= 6; t++) h.push(t, { v: t * 10 });
    expect(h.length).toBe(4);
    expect(rows(h.read())).toEqual([
      [3, 4, 5, 6],
      [30, 40, 50, 60],
    ]);
  });

  it("inserts a gap row when samples stop for longer than maxStepSeconds", () => {
    const h = createHistory(["v"], { maxStepSeconds: 5 });
    h.push(10, { v: 1 });
    h.push(15, { v: 2 });
    h.push(40, { v: 3 });
    const [t, v] = rows(h.read());
    expect(t).toEqual([10, 15, 27.5, 40]);
    expect(Number.isNaN(v[2])).toBe(true);
    expect(toGapAware(h.read(), 1)[1]).toEqual([1, 2, null, 3]);
  });

  it("rejects a time that is not after the previous row", () => {
    const h = createHistory(["v"]);
    expect(h.push(10, { v: 1 })).toBe(true);
    expect(h.push(10, { v: 2 })).toBe(false);
    expect(h.push(9, { v: 3 })).toBe(false);
    expect(h.push(Number.NaN, { v: 4 })).toBe(false);
    expect(rows(h.read())).toEqual([[10], [1]]);
  });

  it("reports the latest value, null for a gap or an unknown series", () => {
    const h = createHistory(["v"]);
    expect(h.latest("v")).toBeNull();
    h.push(1, { v: 0 });
    expect(h.latest("v")).toBe(0);
    h.push(2, { v: null });
    expect(h.latest("v")).toBeNull();
    expect(h.latest("nope")).toBeNull();
  });

  it("notifies subscribers on every write and caches reads between writes", () => {
    const h = createHistory(["v"]);
    const listener = vi.fn();
    const unsubscribe = h.subscribe(listener);
    h.push(1, { v: 1 });
    const first = h.read();
    expect(h.read()).toBe(first);
    h.pushGap(2);
    expect(listener).toHaveBeenCalledTimes(2);
    expect(h.read()).not.toBe(first);
    h.clear();
    expect(listener).toHaveBeenCalledTimes(3);
    expect(h.length).toBe(0);
    expect(rows(h.read())).toEqual([[], []]);
    unsubscribe();
    h.push(3, { v: 1 });
    expect(listener).toHaveBeenCalledTimes(3);
  });
});
