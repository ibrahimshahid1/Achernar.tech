/*
 * Fixture data for the /__lab page (redesign plan 1.2 rule 9). Made up,
 * deterministic, never fetched. Lab only.
 */

import type { TimeSeriesData, TimeSeriesSource } from "./timeSeriesModel";

/* Fixed fixture clock: 2026-10-15 03:00:00 UTC. */
export const T0 = Date.UTC(2026, 9, 15, 3, 0, 0) / 1000;

export function wave(i: number, base: number, amp: number, period: number, seed: number): number {
  const noise = Math.sin(i * 12.9898 + seed * 78.233) * 43758.5453;
  return base + amp * Math.sin((i / period) * Math.PI * 2) + (noise - Math.floor(noise) - 0.5) * amp * 0.3;
}

/* 10 min at 1 Hz, with a 40 s dropout (null gap) in both series. */
export function hfrFixture(): TimeSeriesData {
  const n = 600;
  const xs = new Array<number>(n);
  const hfr = new Array<number | null>(n);
  const fwhm = new Array<number | null>(n);
  for (let i = 0; i < n; i++) {
    xs[i] = T0 + i;
    const gap = i >= 300 && i < 340;
    hfr[i] = gap ? null : wave(i, 2.8, 0.25, 180, 1);
    fwhm[i] = gap ? null : wave(i, 3.6, 0.3, 180, 2);
  }
  return [xs, hfr, fwhm];
}

export function manySeriesFixture(): TimeSeriesData {
  const n = 300;
  const xs = Array.from({ length: n }, (_, i) => T0 + i);
  const cols = Array.from({ length: 6 }, (_, s) => Array.from({ length: n }, (_, i) => wave(i, 10 + s * 4, 1.5, 120, s + 3)));
  return [xs, ...cols];
}

/*
 * A local 20 Hz source, to show the 4 Hz redraw throttle. The timer runs only
 * while at least one chart is subscribed. Every 15 s it drops 2 s of samples.
 */
export function liveFixtureSource(): TimeSeriesSource {
  const capacity = 1200;
  let xs: number[] = [];
  let ys: (number | null)[] = [];
  let i = 0;
  let timer: ReturnType<typeof setInterval> | null = null;
  const listeners = new Set<() => void>();
  const tick = () => {
    i++;
    xs = [...xs, Date.now() / 1000].slice(-capacity);
    ys = [...ys, i % 300 < 40 ? null : wave(i, 2.9, 0.3, 400, 7)].slice(-capacity);
    for (const l of listeners) l();
  };
  return {
    read: () => [xs, ys],
    subscribe(listener) {
      listeners.add(listener);
      if (timer === null) timer = setInterval(tick, 50);
      return () => {
        listeners.delete(listener);
        if (listeners.size === 0 && timer !== null) {
          clearInterval(timer);
          timer = null;
        }
      };
    },
  };
}
