/*
 * Measurement history: typed-array ring buffers (redesign plan 7.3, 9.1 M3).
 *
 * - Fixed capacity, 3600 rows by default: one hour at 1 Hz, about 29 kB per
 *   series, with no allocation per sample.
 * - Gaps are explicit. A sample that is null, undefined or not finite is
 *   stored as NaN, which TimeSeries' toGapAware turns into null, so the line
 *   breaks instead of joining across a stale or unmeasured second. A
 *   placeholder 0 must never reach here as a value (plan 4.6).
 * - When samples stop for longer than `maxStepSeconds` (a hidden tab, a lost
 *   socket), a gap row is inserted between the two, so uPlot does not draw a
 *   line across the silence.
 * - Time is epoch seconds and strictly increasing; an earlier or repeated
 *   time is rejected rather than reordering the buffer.
 * - It is a TimeSeriesSource: read() returns column-aligned data in
 *   chronological order, cached until the next write.
 */

import type { TimeSeriesData, TimeSeriesSource } from "@/components/instrument/timeSeriesModel";

export const DEFAULT_HISTORY_CAPACITY = 3600;
export const DEFAULT_MAX_STEP_SECONDS = 5;

export type HistorySample = number | null | undefined;

export interface HistoryOptions {
  /** Rows kept; the oldest is overwritten. Default 3600. */
  capacity?: number;
  /** A longer step between samples gets a gap row. Default 5 s; Infinity disables. */
  maxStepSeconds?: number;
}

export interface History extends TimeSeriesSource {
  readonly seriesIds: readonly string[];
  readonly capacity: number;
  /** Rows held, gap rows included. */
  readonly length: number;
  /**
   * Record one row at `tSeconds`, values by series id (missing ids are gaps).
   * Returns false when the time is not after the previous row.
   */
  push(tSeconds: number, values: Readonly<Record<string, HistorySample>>): boolean;
  /** Record a row with every series a gap. */
  pushGap(tSeconds: number): boolean;
  /** The newest value of a series, or null when its newest row is a gap or there is none. */
  latest(seriesId: string): number | null;
  clear(): void;
}

const toStored = (v: HistorySample): number => (typeof v === "number" && Number.isFinite(v) ? v : Number.NaN);

export function createHistory(seriesIds: readonly string[], options: HistoryOptions = {}): History {
  const capacity = Math.max(1, Math.floor(options.capacity ?? DEFAULT_HISTORY_CAPACITY));
  const maxStep = options.maxStepSeconds ?? DEFAULT_MAX_STEP_SECONDS;
  const ids = [...seriesIds];
  const times = new Float64Array(capacity);
  const columns = ids.map(() => new Float64Array(capacity));
  const listeners = new Set<() => void>();
  // `head` is where the next row goes; rows run from head - length (mod capacity).
  let head = 0;
  let length = 0;
  let cache: TimeSeriesData | null = null;

  const lastTime = () => (length === 0 ? Number.NEGATIVE_INFINITY : times[(head - 1 + capacity) % capacity]);

  const write = (t: number, row: (index: number) => number) => {
    times[head] = t;
    for (let s = 0; s < columns.length; s++) columns[s][head] = row(s);
    head = (head + 1) % capacity;
    length = Math.min(capacity, length + 1);
  };

  const notify = () => {
    cache = null;
    for (const listener of [...listeners]) listener();
  };

  const record = (t: number, row: (index: number) => number): boolean => {
    if (!Number.isFinite(t)) return false;
    const previous = lastTime();
    if (t <= previous) return false;
    // A silence longer than maxStep must read as a gap, not as a straight line.
    if (length > 0 && t - previous > maxStep) write(previous + (t - previous) / 2, () => Number.NaN);
    write(t, row);
    notify();
    return true;
  };

  const ordered = (source: Float64Array): Float64Array => {
    const out = new Float64Array(length);
    const start = (head - length + capacity) % capacity;
    const firstPart = Math.min(length, capacity - start);
    out.set(source.subarray(start, start + firstPart), 0);
    if (firstPart < length) out.set(source.subarray(0, length - firstPart), firstPart);
    return out;
  };

  return {
    seriesIds: ids,
    capacity,
    get length() {
      return length;
    },
    push(tSeconds, values) {
      return record(tSeconds, (s) => toStored(values[ids[s]]));
    },
    pushGap(tSeconds) {
      return record(tSeconds, () => Number.NaN);
    },
    latest(seriesId) {
      const s = ids.indexOf(seriesId);
      if (s < 0 || length === 0) return null;
      const v = columns[s][(head - 1 + capacity) % capacity];
      return Number.isNaN(v) ? null : v;
    },
    clear() {
      head = 0;
      length = 0;
      notify();
    },
    read() {
      if (!cache) cache = [ordered(times), ...columns.map(ordered)] as TimeSeriesData;
      return cache;
    },
    subscribe(listener) {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
  };
}
