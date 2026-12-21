/*
 * What the preview service publishes about the stream (plan 5.4 item 5, 4.7,
 * 6.1.2). The service (`previewService.ts`) is the only writer, at 4 Hz or
 * less; the header activity sentence, the alert feed and Diagnostics read it.
 *
 * Nothing here is per frame: frames never touch React state.
 */

import { create } from "zustand";

export type PreviewSource = "live" | "relay";

export interface PreviewStats {
  /** Mounted viewers. The service closes its stream at 0, so the fields below go quiet. */
  subscribers: number;
  /** The path frames arrive on: the `/camera/stream` WebSocket, or relay snapshots. Null while closed. */
  source: PreviewSource | null;
  /** When the page began waiting for frames: the first subscriber, or live view seen on, whichever is later. */
  waitingSince: number | null;
  /** When the last frame that passed the freshness checks arrived (ms, this page's clock). */
  lastFreshFrameAt: number | null;
  /** Fresh frames per second over the last ~2 s; null while unknown. */
  fps: number | null;
  /** Frames drawn per second, for "displaying 14 of 29 fps" (plan 9.5). */
  displayedFps: number | null;
  /** The last fresh frame's size and encoding as the source reports them. */
  width: number | null;
  height: number | null;
  encoding: string | null;
  /** Running median of receivedAt − source timestamp (lib/telemetry/clock.ts); null until enough samples. */
  medianOffsetMs: number | null;
  /** Frames are arriving but failing freshness on a steady offset: the skew in ms (plan 6.1.12). */
  consistentSkewMs: number | null;
}

export const EMPTY_PREVIEW_STATS: Readonly<PreviewStats> = {
  subscribers: 0,
  source: null,
  waitingSince: null,
  lastFreshFrameAt: null,
  fps: null,
  displayedFps: null,
  width: null,
  height: null,
  encoding: null,
  medianOffsetMs: null,
  consistentSkewMs: null,
};

export const usePreviewStats = create<PreviewStats>(() => ({ ...EMPTY_PREVIEW_STATS }));

/** The service's write path; merges, so callers send only what changed. */
export function publishPreviewStats(patch: Partial<PreviewStats>): void {
  usePreviewStats.setState(patch);
}

export interface PreviewDiagnostics {
  /** The newest preview packet arrival represented by this snapshot. */
  at: number;
  transport: "socket" | "snapshot" | "relay";
  offsetMs: number | null;
  skewMs: number | null;
  samples: number;
  freshFps: number;
  deliveredFps: number;
  duplicateOrOlder: number;
  decodeP95: number | null;
}

/** Retain one summary so Diagnostics can inspect the preview after Observe closes. */
export const usePreviewDiagnostics = create<{ sample: PreviewDiagnostics | null }>(() => ({ sample: null }));

export const DECODE_SAMPLE_COUNT = 60;

export function p95Decode(samples: Float32Array, count: number): number | null {
  const n = Math.min(samples.length, count);
  return n ? samples.slice(0, n).sort()[Math.ceil(n * 0.95) - 1] : null;
}
