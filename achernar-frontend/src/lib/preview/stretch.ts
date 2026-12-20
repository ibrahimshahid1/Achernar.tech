/*
 * Display stretch for the 8-bit preview (redesign plan 6.1.2 "Display
 * transforms"). Display only: saved data is never changed.
 *
 * Boost is the midtone transfer function with the PixInsight, Siril and
 * KStars defaults: shadow clip at median − 2.8 × 1.4826 × MAD, target
 * background 0.25, channels linked. It runs on a display-referred camera
 * JPEG, so it is labelled "Boost · display only · 8-bit camera JPEG", never
 * "STF". Statistics come from a 1:6 sample at most once per second and are
 * smoothed (EMA, α = 0.3) so the picture does not pump. A degenerate MAD
 * skips the clip; a frame with no signal range is not stretched at all.
 *
 * Manual and locked Boost use the same transfer function.
 */

export type StretchMode = "off" | "boost" | "manual";

export const STRETCH_MODES: readonly StretchMode[] = ["off", "boost", "manual"];

export const BOOST_LABEL = "Boost · display only · 8-bit camera JPEG";
export const NO_RANGE_LABEL = "No signal range to stretch";

/** Shadow clip in normalised MADs (negative: below the median). */
export const SHADOW_CLIP_MADN = -2.8;
/** Where the sky background lands after the stretch. */
export const TARGET_BACKGROUND = 0.25;
/** MAD → σ for a normal distribution. */
export const MAD_TO_SIGMA = 1.4826;
/** Every 6th pixel in x and y. */
export const SAMPLE_STEP = 6;
/** Statistics are refreshed at most this often. */
export const SAMPLE_INTERVAL_MS = 1000;
export const EMA_ALPHA = 0.3;

/** The black, midtone and white points of the transfer function, 0..1. */
export interface StretchParams {
  black: number;
  mid: number;
  white: number;
}

/** Linked statistics of the R, G and B values, normalised to 0..1. */
export interface SampleStats {
  median: number;
  mad: number;
  min: number;
  max: number;
  /** Values counted (three per sampled pixel). */
  n: number;
}

/** The median bin of a 256-bin histogram holding `n` values. */
function histogramMedian(hist: Uint32Array, n: number): number {
  const half = n / 2;
  let cumulative = 0;
  for (let i = 0; i < hist.length; i += 1) {
    cumulative += hist[i];
    if (cumulative >= half) return i;
  }
  return hist.length - 1;
}

/**
 * Statistics over an RGBA buffer, taking every `step`th pixel in x and y.
 * `null` for an empty buffer. O(pixels / step²) with two 256-bin histograms.
 */
export function sampleStats(data: ArrayLike<number>, width: number, height: number, step: number = 1): SampleStats | null {
  if (width <= 0 || height <= 0 || data.length < width * height * 4) return null;
  const hist = new Uint32Array(256);
  let n = 0;
  let min = 255;
  let max = 0;
  const stride = Math.max(1, Math.floor(step));
  for (let y = 0; y < height; y += stride) {
    for (let x = 0; x < width; x += stride) {
      const i = (y * width + x) * 4;
      for (let c = 0; c < 3; c += 1) {
        const v = data[i + c];
        hist[v] += 1;
        if (v < min) min = v;
        if (v > max) max = v;
      }
      n += 3;
    }
  }
  if (n === 0) return null;
  const median = histogramMedian(hist, n);
  const deviations = new Uint32Array(256);
  for (let v = 0; v < 256; v += 1) if (hist[v]) deviations[Math.abs(v - median)] += hist[v];
  const mad = histogramMedian(deviations, n);
  return { median: median / 255, mad: mad / 255, min: min / 255, max: max / 255, n };
}

/** The midtone transfer function MTF(m, x): 0 → 0, m → 0.5, 1 → 1. */
export function mtf(m: number, x: number): number {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  if (m === x) return 0.5;
  return ((m - 1) * x) / ((2 * m - 1) * x - m);
}

/**
 * Boost parameters for a sample, or `null` when the frame has no signal
 * range to stretch (flat, or the background cannot be placed).
 */
export function boostParams(stats: SampleStats | null): StretchParams | null {
  if (!stats || stats.n === 0 || !(stats.max > stats.min)) return null;
  const madn = MAD_TO_SIGMA * stats.mad;
  // A degenerate MAD (most values identical) gives no clip point: skip the clip.
  const black = madn > 0 ? Math.min(1, Math.max(0, stats.median + SHADOW_CLIP_MADN * madn)) : 0;
  if (black >= 1) return null;
  const background = (stats.median - black) / (1 - black);
  if (!(background > 0 && background < 1)) return null;
  return { black, mid: mtf(TARGET_BACKGROUND, background), white: 1 };
}

/** One value through the stretch, as the shader computes it. */
export function applyStretch(value: number, params: StretchParams): number {
  const range = Math.max(params.white - params.black, 1e-6);
  const x = Math.min(1, Math.max(0, (value - params.black) / range));
  return mtf(params.mid, x);
}

/** Exponential smoothing of the statistics; the range check uses the newest frame. */
export function smoothStats(previous: SampleStats | null, next: SampleStats, alpha: number = EMA_ALPHA): SampleStats {
  if (!previous) return next;
  return {
    median: previous.median + alpha * (next.median - previous.median),
    mad: previous.mad + alpha * (next.mad - previous.mad),
    min: next.min,
    max: next.max,
    n: next.n,
  };
}

/** Boost's running estimate: sample at most once a second, smooth, derive. */
export class BoostEstimator {
  private smoothed: SampleStats | null = null;
  private lastAt = -Infinity;
  private current: StretchParams | null = null;
  private sampled = false;

  /** A new sample is wanted now. */
  due(now: number): boolean {
    return now - this.lastAt >= SAMPLE_INTERVAL_MS;
  }

  /** Feed one sample; returns the parameters to draw with (null: no range). */
  update(stats: SampleStats | null, now: number): StretchParams | null {
    this.lastAt = now;
    this.sampled = true;
    if (!stats) {
      this.current = null;
      return null;
    }
    this.smoothed = smoothStats(this.smoothed, stats);
    this.current = boostParams(this.smoothed);
    return this.current;
  }

  params(): StretchParams | null {
    return this.current;
  }

  /** "ok" with parameters, "no-range" after a sample that had none, null before any sample. */
  status(): "ok" | "no-range" | null {
    if (!this.sampled) return null;
    return this.current ? "ok" : "no-range";
  }

  reset(): void {
    this.smoothed = null;
    this.current = null;
    this.lastAt = -Infinity;
    this.sampled = false;
  }
}
