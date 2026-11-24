/*
 * A leading-and-trailing throttle for state that React reads (plan 6.1.2
 * step 6: HUD and fps values go to a small store, throttled to 4 Hz).
 *
 * `mark()` says "something changed". The first mark after a quiet interval
 * flushes at once (so a key press updates the HUD without delay); later marks
 * inside the interval collapse into one trailing flush. The flush pulls the
 * current values itself, so nothing is queued per frame.
 */

export const UI_PUBLISH_INTERVAL_MS = 250;

export interface Throttle {
  /** Something changed; flush now or at the end of the interval. */
  mark(): void;
  /** Flush now and cancel any trailing flush. */
  flushNow(): void;
  /** Drop a pending trailing flush without flushing. */
  cancel(): void;
}

export function createThrottle(
  flush: () => void,
  intervalMs: number = UI_PUBLISH_INTERVAL_MS,
  now: () => number = () => performance.now(),
): Throttle {
  let last = -Infinity;
  let timer: ReturnType<typeof setTimeout> | null = null;

  const run = () => {
    timer = null;
    last = now();
    flush();
  };

  return {
    mark() {
      if (timer !== null) return;
      const wait = last + intervalMs - now();
      if (wait <= 0) run();
      else timer = setTimeout(run, wait);
    },
    flushNow() {
      if (timer !== null) clearTimeout(timer);
      run();
    },
    cancel() {
      if (timer !== null) clearTimeout(timer);
      timer = null;
    },
  };
}
