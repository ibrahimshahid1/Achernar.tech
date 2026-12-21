/*
 * TimeSeries logic without a canvas (redesign plan D7, 3.5, 3.13, 7.2).
 * Everything uPlot-facing that can be decided without drawing lives here and
 * is unit-tested; TimeSeries.tsx only wires it to a uPlot instance.
 *
 * - Strokes are functions of the current token object, so a theme change is
 *   `redraw(false)`. Night dashes are fixed at creation, so entering or
 *   leaving Night recreates the chart.
 * - Redraws are throttled to 4 Hz or less and paused while hidden.
 * - Gaps are honoured: null breaks the line (spanGaps false), and undefined,
 *   NaN and ±Infinity become null so uPlot never joins across them.
 * - Night shows at most four series, told apart by dash pattern.
 * - Ticks are 24 h times and numbers with the U+2212 minus, in well-fg-muted:
 *   text never takes a series colour.
 */

import type uPlot from "uplot";
import { formatNumber } from "@/lib/format";
import type { ThemeName, ThemeTokens } from "@/lib/theme/useThemeTokens";

export type VizSlot = 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8;

export interface SeriesSpec {
  id: string;
  label: string;
  /** Fixed categorical slot (plan 3.5): never cycled, never recoloured on filter. */
  slot: VizSlot;
  unit?: string;
  /** Dashed in every theme for shadow comparisons. */
  dashed?: boolean;
}

/** Column-aligned data: x in epoch seconds, then one array per series. null is a gap. */
export type TimeSeriesData = readonly [ArrayLike<number>, ...ArrayLike<number | null | undefined>[]];

/** Where a chart gets its data. A future history ring buffer (M3) implements the same shape. */
export interface TimeSeriesSource {
  read(): TimeSeriesData;
  /** Called when new data is available. Returns the unsubscribe. */
  subscribe(listener: () => void): () => void;
}

/** A source that never changes (fixtures, captured runs). */
export function staticSource(data: TimeSeriesData): TimeSeriesSource {
  return { read: () => data, subscribe: () => () => {} };
}

export const MAX_REDRAW_HZ = 4;
export const NIGHT_MAX_SERIES = 4;
export const LINE_WIDTH = 2;
export const MARKER_SIZE = 8;
/** Minimum px between time ticks, so "03:00:30" labels never touch. */
export const TIME_TICK_SPACE = 84;

export type DashKind = "solid" | "dash" | "dot";

/** Night line style per slot (plan 3.5 table). */
export const NIGHT_SLOT_DASH: Readonly<Record<VizSlot, DashKind>> = {
  1: "solid",
  2: "solid",
  3: "solid",
  4: "dash",
  5: "dash",
  6: "dash",
  7: "dot",
  8: "dot",
};

export const DASH_PATTERN: Readonly<Record<DashKind, readonly number[] | undefined>> = {
  solid: undefined,
  dash: [6, 4],
  dot: [2, 3],
};

/** The uPlot `dash` for a series: only Night uses dashes. */
export function seriesDash(slot: VizSlot, night: boolean): number[] | undefined {
  const pattern = night ? DASH_PATTERN[NIGHT_SLOT_DASH[slot]] : undefined;
  return pattern ? [...pattern] : undefined;
}

/** The series colour for a slot, from the current tokens. */
export function seriesStroke(tokens: ThemeTokens, slot: VizSlot): string {
  return tokens.viz[slot - 1] ?? "";
}

/** Chart chrome colours from the current tokens. */
export function chartChrome(tokens: ThemeTokens) {
  return {
    /** Tick labels: well-fg-muted, never a series colour. */
    text: tokens.wellFgMuted,
    ticks: tokens.vizAxis,
    grid: tokens.vizGrid,
    cursor: tokens.vizCursor,
  };
}

/** Night keeps the first four series; the rest are reported, not silently dropped. */
export function visibleSeries(series: readonly SeriesSpec[], night: boolean): { shown: SeriesSpec[]; hiddenCount: number } {
  if (!night || series.length <= NIGHT_MAX_SERIES) return { shown: [...series], hiddenCount: 0 };
  return { shown: series.slice(0, NIGHT_MAX_SERIES), hiddenCount: series.length - NIGHT_MAX_SERIES };
}

/** Changes that need a new uPlot instance (series set, slots). */
export function seriesStructureKey(series: readonly SeriesSpec[]): string {
  return series.map((s) => `${s.id}:${s.slot}:${s.dashed ?? false}`).join("|");
}

export type ThemeChangeAction = "redraw" | "recreate";

/** A token or theme change redraws; entering or leaving Night recreates (dash patterns are fixed at creation). */
export function themeChangeAction(previous: ThemeName, next: ThemeName): ThemeChangeAction {
  return (previous === "night") !== (next === "night") ? "recreate" : "redraw";
}

export interface ChartIdentity {
  night: boolean;
  structure: string;
}

export function needsRecreate(previous: ChartIdentity | null, next: ChartIdentity): boolean {
  return previous === null || previous.night !== next.night || previous.structure !== next.structure;
}

const toGap = (v: number | null | undefined): number | null =>
  typeof v === "number" && Number.isFinite(v) ? v : null;

/**
 * uPlot data with explicit gaps. uPlot joins across `undefined` but breaks on
 * `null`, so everything that is not a finite number becomes null. Series
 * shorter than x are padded with null; missing series are all-null.
 */
export function toGapAware(data: TimeSeriesData, seriesCount: number): uPlot.AlignedData {
  const xs = Array.from(data[0] ?? [], (x) => x);
  const out: (number | null)[][] = [];
  for (let s = 0; s < seriesCount; s++) {
    const ys = data[s + 1];
    const col = new Array<number | null>(xs.length);
    for (let i = 0; i < xs.length; i++) col[i] = ys ? toGap(ys[i]) : null;
    out.push(col);
  }
  return [xs, ...out] as uPlot.AlignedData;
}

/** True when there is not one finite y value to draw. */
export function isEmptyData(data: uPlot.AlignedData): boolean {
  for (let s = 1; s < data.length; s++) {
    const col = data[s];
    for (let i = 0; i < col.length; i++) if (typeof col[i] === "number") return false;
  }
  return true;
}

export interface SchedulerOptions {
  maxHz?: number;
  now?: () => number;
  setTimer?: (fn: () => void, ms: number) => unknown;
  clearTimer?: (handle: unknown) => void;
}

export interface RedrawScheduler {
  /** New data is available; flush at the next allowed moment. */
  request(): void;
  /** Hidden pauses flushing; becoming visible flushes anything pending. */
  setVisible(visible: boolean): void;
  dispose(): void;
}

/**
 * Coalesces data notifications into at most `maxHz` flushes per second, and
 * none while hidden. The first request flushes on the next tick.
 */
export function createRedrawScheduler(flush: () => void, options: SchedulerOptions = {}): RedrawScheduler {
  const interval = 1000 / Math.max(0.1, Math.min(MAX_REDRAW_HZ, options.maxHz ?? MAX_REDRAW_HZ));
  const now = options.now ?? (() => Date.now());
  const setTimer = options.setTimer ?? ((fn, ms) => setTimeout(fn, ms));
  const clearTimer = options.clearTimer ?? ((h) => clearTimeout(h as ReturnType<typeof setTimeout>));
  let visible = true;
  let pending = false;
  let disposed = false;
  let last = Number.NEGATIVE_INFINITY;
  let timer: unknown = null;

  const run = () => {
    timer = null;
    if (disposed || !visible || !pending) return;
    pending = false;
    last = now();
    flush();
  };

  const schedule = () => {
    if (disposed || !visible || !pending || timer !== null) return;
    // Clamp, so a clock that jumps backwards cannot freeze the chart.
    const wait = Math.min(interval, Math.max(0, last + interval - now()));
    timer = setTimer(run, wait);
  };

  return {
    request() {
      pending = true;
      schedule();
    },
    setVisible(next) {
      visible = next;
      if (!visible && timer !== null) {
        clearTimer(timer);
        timer = null;
      }
      schedule();
    },
    dispose() {
      disposed = true;
      if (timer !== null) clearTimer(timer);
      timer = null;
    },
  };
}

const pad2 = (n: number) => String(n).padStart(2, "0");

export type TickZone = "local" | "utc";

/** 24 h tick labels for epoch-second splits: HH:MM:SS below a minute's spacing, else HH:MM; dates at day spacing. */
export function formatTimeTicks(splits: readonly number[], increment: number, zone: TickZone = "local"): string[] {
  return splits.map((s) => {
    const d = new Date(s * 1000);
    const utc = zone === "utc";
    const h = utc ? d.getUTCHours() : d.getHours();
    const m = utc ? d.getUTCMinutes() : d.getMinutes();
    const sec = utc ? d.getUTCSeconds() : d.getSeconds();
    if (increment >= 86400) {
      const y = utc ? d.getUTCFullYear() : d.getFullYear();
      const mo = (utc ? d.getUTCMonth() : d.getMonth()) + 1;
      const day = utc ? d.getUTCDate() : d.getDate();
      return `${y}-${pad2(mo)}-${pad2(day)}`;
    }
    return increment < 60 ? `${pad2(h)}:${pad2(m)}:${pad2(sec)}` : `${pad2(h)}:${pad2(m)}`;
  });
}

/** Decimals a tick increment needs: 0.25 → 2, 5 → 0. */
export function tickDecimals(increment: number): number {
  if (!(increment > 0) || !Number.isFinite(increment)) return 0;
  let decimals = 0;
  while (decimals < 6 && Math.abs(Math.round(increment * 10 ** decimals) - increment * 10 ** decimals) > 1e-9) decimals++;
  return decimals;
}

/** Value tick labels with fixed decimals for the increment and the U+2212 minus (mono canvas font). */
export function formatValueTicks(splits: readonly number[], increment: number): string[] {
  const decimals = tickDecimals(increment);
  return splits.map((v) => formatNumber(v, { decimals, mono: true }));
}

/** The x range for a trailing window: [max − window, max]. Without data, the window ending now. */
export function windowRange(windowSeconds: number | undefined, min: number | null, max: number | null, nowSeconds: number): [number, number] {
  if (!windowSeconds || windowSeconds <= 0) {
    if (min === null || max === null) return [nowSeconds - 60, nowSeconds];
    return min === max ? [min - 1, max + 1] : [min, max];
  }
  const end = max ?? nowSeconds;
  return [end - windowSeconds, end];
}

export interface BuildOptionsInput {
  series: readonly SeriesSpec[];
  night: boolean;
  /** Read at draw time, so redraw(false) picks up new tokens. */
  getTokens: () => ThemeTokens;
  /** Tokens at creation, for the canvas font (12 px floor in Night). */
  initialTokens: ThemeTokens;
  width: number;
  height: number;
  windowSeconds?: number;
  zone?: TickZone;
  tzDate?: (ts: number) => Date;
  now?: () => number;
  syncKey?: string;
}

/** The complete uPlot options for a chart. Pure: no uPlot runtime is needed to build or test them. */
export function buildChartOptions(input: BuildOptionsInput): uPlot.Options {
  const { series, night, getTokens, initialTokens, width, height, windowSeconds, zone = "local" } = input;
  const now = input.now ?? (() => Date.now() / 1000);
  const font = `${initialTokens.textXsPx}px ${initialTokens.fontMono}`;
  const chrome = () => chartChrome(getTokens());
  const axis = {
    stroke: () => chrome().text,
    font,
    grid: { stroke: () => chrome().grid, width: 1 },
    ticks: { stroke: () => chrome().ticks, width: 1, size: 4 },
    border: { show: false },
  } satisfies uPlot.Axis;

  return {
    width: Math.max(1, Math.floor(width)),
    height: Math.max(1, Math.floor(height)),
    pxAlign: 1,
    legend: { show: false },
    cursor: {
      y: false,
      sync: input.syncKey ? { key: input.syncKey, scales: ["x", null] } : undefined,
      points: { show: false },
      drag: { x: false, y: false, setScale: false },
    },
    select: { show: false, left: 0, top: 0, width: 0, height: 0 },
    scales: {
      x: {
        time: true,
        range: (_u, min, max) => windowRange(windowSeconds, min ?? null, max ?? null, now()),
      },
      y: { auto: true },
    },
    tzDate: zone === "utc" ? input.tzDate : undefined,
    axes: [
      // HH:MM:SS is about 8 mono characters: keep ticks far enough apart at the 12 px Night size.
      { ...axis, space: TIME_TICK_SPACE, values: (_u, splits, _ai, _space, incr) => formatTimeTicks(splits, incr, zone) },
      { ...axis, size: 52, values: (_u, splits, _ai, _space, incr) => formatValueTicks(splits, incr) },
    ],
    series: [
      {},
      ...series.map(
        (s): uPlot.Series => ({
          label: s.label,
          stroke: () => seriesStroke(getTokens(), s.slot),
          width: LINE_WIDTH,
          dash: s.dashed ? [...DASH_PATTERN.dash!] : seriesDash(s.slot, night),
          spanGaps: false,
          points: {
            size: MARKER_SIZE,
            width: 0,
            fill: () => seriesStroke(getTokens(), s.slot),
          },
        }),
      ),
    ],
  };
}
