import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { ThemeTokens } from "@/lib/theme/useThemeTokens";
import {
  buildChartOptions,
  createRedrawScheduler,
  formatTimeTicks,
  formatValueTicks,
  isEmptyData,
  needsRecreate,
  NIGHT_MAX_SERIES,
  seriesDash,
  seriesStroke,
  seriesStructureKey,
  themeChangeAction,
  tickDecimals,
  toGapAware,
  visibleSeries,
  windowRange,
  type SeriesSpec,
  type VizSlot,
} from "./timeSeriesModel";

function tokens(prefix: string, textXsPx = 11): ThemeTokens {
  return {
    viewport: `${prefix}-viewport`,
    plot: `${prefix}-plot`,
    wellFg: `${prefix}-well-fg`,
    wellFgMuted: `${prefix}-well-fg-muted`,
    wellPlate: `${prefix}-well-plate`,
    vizGrid: `${prefix}-grid`,
    vizAxis: `${prefix}-axis`,
    vizCursor: `${prefix}-cursor`,
    viz: [1, 2, 3, 4, 5, 6, 7, 8].map((n) => `${prefix}-viz-${n}`),
    status: { off: "", standby: "", normal: "", active: "", caution: "", serious: "", critical: "" },
    fg: "",
    fgSecondary: "",
    fgTertiary: "",
    border: "",
    borderStrong: "",
    textXsPx,
    fontMono: '"JetBrains Mono Variable", monospace',
  };
}

const series = (n: number): SeriesSpec[] =>
  Array.from({ length: n }, (_, i) => ({ id: `s${i + 1}`, label: `S${i + 1}`, slot: (i + 1) as VizSlot }));

describe("token-to-stroke mapping", () => {
  it("maps slots to viz tokens in fixed order", () => {
    const t = tokens("g");
    expect(seriesStroke(t, 1)).toBe("g-viz-1");
    expect(seriesStroke(t, 8)).toBe("g-viz-8");
  });

  it("builds strokes as functions of the current tokens, so redraw(false) picks up a theme change", () => {
    let current = tokens("graphite");
    const opts = buildChartOptions({
      series: series(2),
      night: false,
      getTokens: () => current,
      initialTokens: current,
      width: 400,
      height: 160,
    });
    const s1 = opts.series[1];
    const axis = opts.axes![0];
    const stroke = s1.stroke as () => string;
    const axisStroke = axis.stroke as () => string;
    const grid = axis.grid!.stroke as () => string;
    const ticks = axis.ticks!.stroke as () => string;
    expect(stroke()).toBe("graphite-viz-1");
    expect(axisStroke()).toBe("graphite-well-fg-muted");
    expect(grid()).toBe("graphite-grid");
    expect(ticks()).toBe("graphite-axis");
    current = tokens("night");
    expect(stroke()).toBe("night-viz-1");
    expect(axisStroke()).toBe("night-well-fg-muted");
    expect(grid()).toBe("night-grid");
  });

  it("never colours text with a series colour", () => {
    const t = tokens("g");
    const opts = buildChartOptions({ series: series(3), night: false, getTokens: () => t, initialTokens: t, width: 1, height: 1 });
    for (const axis of opts.axes!) expect((axis.stroke as () => string)()).toBe("g-well-fg-muted");
  });

  it("honours null gaps: spanGaps is off on every series", () => {
    const t = tokens("g");
    const opts = buildChartOptions({ series: series(3), night: false, getTokens: () => t, initialTokens: t, width: 1, height: 1 });
    for (const s of opts.series.slice(1)) expect(s.spanGaps).toBe(false);
  });

  it("uses 2 px lines, 8 px markers, no uPlot legend, and the canvas font from the tokens", () => {
    const t = tokens("n", 12);
    const opts = buildChartOptions({ series: series(1), night: true, getTokens: () => t, initialTokens: t, width: 1, height: 1 });
    expect(opts.series[1].width).toBe(2);
    expect(opts.series[1].points?.size).toBe(8);
    expect(opts.legend?.show).toBe(false);
    expect(opts.axes![0].font).toBe('12px "JetBrains Mono Variable", monospace');
    expect(opts.axes![0].space).toBe(84);
  });
});

describe("Night", () => {
  it("dashes only in Night, per the plan 3.5 slot table", () => {
    expect(seriesDash(1, false)).toBeUndefined();
    expect(seriesDash(4, false)).toBeUndefined();
    expect([1, 2, 3].map((s) => seriesDash(s as VizSlot, true))).toEqual([undefined, undefined, undefined]);
    expect(seriesDash(4, true)).toEqual([6, 4]);
    expect(seriesDash(6, true)).toEqual([6, 4]);
    expect(seriesDash(7, true)).toEqual([2, 3]);
  });

  it("puts the dash into the uPlot series at creation", () => {
    const t = tokens("n");
    const opts = buildChartOptions({ series: series(4), night: true, getTokens: () => t, initialTokens: t, width: 1, height: 1 });
    expect(opts.series[4].dash).toEqual([6, 4]);
    expect(opts.series[1].dash).toBeUndefined();
  });

  it("keeps at most four series and reports the rest", () => {
    expect(visibleSeries(series(6), true)).toMatchObject({ hiddenCount: 2 });
    expect(visibleSeries(series(6), true).shown).toHaveLength(NIGHT_MAX_SERIES);
    expect(visibleSeries(series(6), false)).toMatchObject({ hiddenCount: 0 });
    expect(visibleSeries(series(3), true).shown).toHaveLength(3);
  });

  it("recreates on entering or leaving Night, and only redraws otherwise", () => {
    expect(themeChangeAction("graphite", "night")).toBe("recreate");
    expect(themeChangeAction("night", "daylight")).toBe("recreate");
    expect(themeChangeAction("graphite", "daylight")).toBe("redraw");
    expect(themeChangeAction("daylight", "graphite")).toBe("redraw");
    expect(themeChangeAction("night", "night")).toBe("redraw");
  });

  it("needsRecreate follows Night and the series structure", () => {
    const a = { night: false, structure: seriesStructureKey(series(2)) };
    expect(needsRecreate(null, a)).toBe(true);
    expect(needsRecreate(a, { ...a })).toBe(false);
    expect(needsRecreate(a, { ...a, night: true })).toBe(true);
    expect(needsRecreate(a, { ...a, structure: seriesStructureKey(series(3)) })).toBe(true);
  });
});

describe("gaps", () => {
  it("turns undefined, NaN and infinities into null so uPlot breaks the line", () => {
    const data = toGapAware([[1, 2, 3, 4, 5], [1, undefined, Number.NaN, Infinity, 5]], 1);
    expect(data).toEqual([[1, 2, 3, 4, 5], [1, null, null, null, 5]]);
  });

  it("keeps explicit nulls and pads short or missing series", () => {
    const data = toGapAware([[1, 2, 3], [null, 2]], 2);
    expect(data).toEqual([[1, 2, 3], [null, 2, null], [null, null, null]]);
  });

  it("detects data with nothing to draw", () => {
    expect(isEmptyData(toGapAware([[1, 2], [null, null]], 1))).toBe(true);
    expect(isEmptyData(toGapAware([[1, 2], [null, 0]], 1))).toBe(false);
    expect(isEmptyData(toGapAware([[], []], 1))).toBe(true);
  });
});

describe("redraw throttle", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.setSystemTime(0);
  });
  afterEach(() => vi.useRealTimers());

  /** Flush times under a feed of `hz` requests per second for `ms`. */
  function run(hz: number, ms: number, maxHz?: number): number[] {
    const times: number[] = [];
    const scheduler = createRedrawScheduler(() => times.push(Date.now()), { maxHz });
    const every = 1000 / hz;
    for (let t = 0; t < ms; t += every) {
      scheduler.request();
      vi.advanceTimersByTime(every);
    }
    scheduler.dispose();
    return times;
  }

  const gaps = (times: number[]) => times.slice(1).map((t, i) => t - times[i]);

  it("coalesces a 20 Hz feed into 4 Hz: flushes at least 250 ms apart", () => {
    const times = run(20, 2000);
    expect(times.length).toBeGreaterThanOrEqual(7);
    for (const gap of gaps(times)) expect(gap).toBeGreaterThanOrEqual(250);
    // No more than four in any one-second window.
    for (const t of times) expect(times.filter((u) => u >= t && u < t + 1000).length).toBeLessThanOrEqual(4);
  });

  it("flushes the first request on the next tick", () => {
    const flush = vi.fn();
    const scheduler = createRedrawScheduler(flush);
    scheduler.request();
    expect(flush).not.toHaveBeenCalled();
    vi.advanceTimersByTime(0);
    expect(flush).toHaveBeenCalledTimes(1);
  });

  it("never flushes faster than 4 Hz, even if a higher rate is asked for", () => {
    const times = run(100, 1000, 60);
    for (const gap of gaps(times)) expect(gap).toBeGreaterThanOrEqual(250);
  });

  it("can be slower than the cap", () => {
    const times = run(20, 2000, 1);
    for (const gap of gaps(times)) expect(gap).toBeGreaterThanOrEqual(1000);
  });

  it("pauses while hidden and flushes once when visible again", () => {
    const flush = vi.fn();
    const scheduler = createRedrawScheduler(flush);
    scheduler.setVisible(false);
    for (let i = 0; i < 40; i++) {
      scheduler.request();
      vi.advanceTimersByTime(50);
    }
    expect(flush).not.toHaveBeenCalled();
    scheduler.setVisible(true);
    vi.advanceTimersByTime(250);
    expect(flush).toHaveBeenCalledTimes(1);
  });

  it("does nothing without a request, and nothing after dispose", () => {
    const flush = vi.fn();
    const scheduler = createRedrawScheduler(flush);
    vi.advanceTimersByTime(1000);
    expect(flush).not.toHaveBeenCalled();
    scheduler.request();
    scheduler.dispose();
    vi.advanceTimersByTime(1000);
    expect(flush).not.toHaveBeenCalled();
  });

  it("survives a clock that jumps backwards", () => {
    let now = 1_000_000;
    const flush = vi.fn();
    const scheduler = createRedrawScheduler(flush, { now: () => now });
    scheduler.request();
    vi.advanceTimersByTime(0);
    now = 0; // clock set back
    scheduler.request();
    vi.advanceTimersByTime(250);
    expect(flush).toHaveBeenCalledTimes(2);
  });
});

describe("ticks and ranges", () => {
  it("formats 24 h time ticks in UTC", () => {
    const t = Date.UTC(2026, 9, 15, 15, 4, 5) / 1000;
    expect(formatTimeTicks([t], 10, "utc")).toEqual(["15:04:05"]);
    expect(formatTimeTicks([t], 300, "utc")).toEqual(["15:04"]);
    expect(formatTimeTicks([t], 86400, "utc")).toEqual(["2026-10-15"]);
  });

  it("formats value ticks with fixed decimals and the U+2212 minus", () => {
    expect(tickDecimals(0.25)).toBe(2);
    expect(tickDecimals(5)).toBe(0);
    expect(tickDecimals(0.1)).toBe(1);
    expect(formatValueTicks([-0.5, 0, 0.5], 0.5)).toEqual(["\u22120.5", "0.0", "0.5"]);
  });

  it("shows a trailing window ending at the newest point", () => {
    expect(windowRange(60, 100, 500, 999)).toEqual([440, 500]);
    expect(windowRange(60, null, null, 999)).toEqual([939, 999]);
    expect(windowRange(undefined, 100, 500, 999)).toEqual([100, 500]);
    expect(windowRange(undefined, 100, 100, 999)).toEqual([99, 101]);
  });
});
