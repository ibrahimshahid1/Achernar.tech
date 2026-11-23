/*
 * Clock skew between this device and the daemon (redesign plan 4.6 "Clock
 * skew", scenario S12).
 *
 * Preview and COC freshness compare the browser clock with daemon
 * timestamps, so a remote browser whose clock is a few seconds off hides
 * valid frames. The viewer keeps a running median of
 * `receivedAt − sourceTimestamp` over recent frames: transit time plus the
 * clock offset. The freshness rules are not loosened by it; it only explains
 * the blank viewport ("Frames are arriving, but their timestamps are 4.2 s
 * off this device's clock. Check time sync.") and feeds Diagnostics.
 */

import { sourcePreviewFresh } from "@/lib/cameraPreview";

/** Frames kept for the median. */
export const SKEW_WINDOW = 30;
/** Frames older than this are dropped from the estimate. */
export const SKEW_MAX_AGE_MS = 15_000;
/** The alert needs a median offset larger than this (plan 4.6). */
export const SKEW_ALERT_MS = 1000;
/** "Steady": at least this many frames in the window... */
export const SKEW_MIN_SAMPLES = 5;
/** ...the latest within this long... */
export const SKEW_RECENT_MS = 3000;
/** ...and offsets this consistent (median absolute deviation), or it is jitter, not skew. */
export const SKEW_MAX_SPREAD_MS = 500;
/** Share of the window's frames that must fail freshness. */
export const SKEW_FAILING_SHARE = 0.8;

export interface SkewSample {
  /** Daemon source timestamp, epoch ms. */
  sourceMs: number;
  /** Local wall time the frame arrived, epoch ms. */
  receivedAt: number;
}

export interface SkewEstimate {
  /** Median of receivedAt − sourceMs; positive when daemon timestamps lag this clock. `null` without samples. */
  offsetMs: number | null;
  /** Median absolute deviation of the offsets; `null` without samples. */
  spreadMs: number | null;
  samples: number;
  /** Arrival of the newest sample; `null` without samples. */
  latestAt: number | null;
  /** Share of the window's frames that `sourcePreviewFresh` rejected on arrival. */
  failingShare: number;
}

function median(values: readonly number[]): number | null {
  if (values.length === 0) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

/** Robust offset and spread of a set of frames. Pure. */
export function estimateSkew(samples: readonly SkewSample[]): SkewEstimate {
  const offsets = samples.map((s) => s.receivedAt - s.sourceMs);
  const offsetMs = median(offsets);
  const spreadMs = offsetMs === null ? null : median(offsets.map((o) => Math.abs(o - offsetMs)));
  const failing = samples.filter((s) => !sourcePreviewFresh(s.sourceMs, s.receivedAt)).length;
  return {
    offsetMs,
    spreadMs,
    samples: samples.length,
    latestAt: samples.length ? Math.max(...samples.map((s) => s.receivedAt)) : null,
    failingShare: samples.length ? failing / samples.length : 0,
  };
}

/**
 * Frames arrive steadily but fail freshness because of a consistent offset
 * above 1 s. Returns the offset to show, or `null` when there is nothing to
 * say (no frames, too few, stalled, jittery, or passing freshness).
 */
export function consistentSkewMs(estimate: SkewEstimate, now: number): number | null {
  const { offsetMs, spreadMs, samples, latestAt, failingShare } = estimate;
  if (offsetMs === null || spreadMs === null || latestAt === null) return null;
  if (samples < SKEW_MIN_SAMPLES || now - latestAt > SKEW_RECENT_MS) return null;
  if (spreadMs > SKEW_MAX_SPREAD_MS || failingShare < SKEW_FAILING_SHARE) return null;
  return Math.abs(offsetMs) > SKEW_ALERT_MS ? offsetMs : null;
}

export interface SkewTracker {
  /** Record one accepted frame. Non-finite times are ignored. */
  add(sourceMs: number, receivedAt: number): void;
  /** The estimate over frames received in the last 15 s. */
  estimate(now: number): SkewEstimate;
  reset(): void;
}

/** A running window of the latest frames (30, none older than 15 s). */
export function createSkewTracker(window = SKEW_WINDOW, maxAgeMs = SKEW_MAX_AGE_MS): SkewTracker {
  let samples: SkewSample[] = [];
  return {
    add(sourceMs, receivedAt) {
      if (!Number.isFinite(sourceMs) || !Number.isFinite(receivedAt)) return;
      samples.push({ sourceMs, receivedAt });
      if (samples.length > window) samples = samples.slice(samples.length - window);
    },
    estimate(now) {
      samples = samples.filter((s) => now - s.receivedAt <= maxAgeMs);
      return estimateSkew(samples);
    },
    reset() {
      samples = [];
    },
  };
}
