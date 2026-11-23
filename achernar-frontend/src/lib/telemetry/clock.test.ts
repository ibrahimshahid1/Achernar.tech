import { describe, expect, it } from "vitest";
import { consistentSkewMs, createSkewTracker, estimateSkew, type SkewSample } from "./clock";

/** Frames at `hz`, `count` of them ending at `end`, whose source clock is `offset` ms behind ours. */
function frames(count: number, offset: number, end = 100_000, hz = 5, jitter: (i: number) => number = () => 0): SkewSample[] {
  const step = 1000 / hz;
  return Array.from({ length: count }, (_, i) => {
    const receivedAt = end - (count - 1 - i) * step;
    return { receivedAt, sourceMs: receivedAt - offset - jitter(i) };
  });
}

describe("estimateSkew", () => {
  it("takes the median offset, robust to one late frame", () => {
    const samples = frames(5, 4200);
    samples[2] = { ...samples[2], sourceMs: samples[2].sourceMs - 30_000 };
    const estimate = estimateSkew(samples);
    expect(estimate.offsetMs).toBe(4200);
    expect(estimate.spreadMs).toBe(0);
    expect(estimate.samples).toBe(5);
    expect(estimate.latestAt).toBe(100_000);
    expect(estimate.failingShare).toBe(1);
  });

  it("has no offset without samples", () => {
    expect(estimateSkew([])).toEqual({ offsetMs: null, spreadMs: null, samples: 0, latestAt: null, failingShare: 0 });
  });
});

describe("consistentSkewMs (plan 4.6, S12)", () => {
  const now = 100_000;

  it("reports frames that arrive steadily but fail freshness by a consistent offset", () => {
    expect(consistentSkewMs(estimateSkew(frames(10, 4200)), now)).toBe(4200);
    // A device clock behind the daemon: timestamps from the future.
    expect(consistentSkewMs(estimateSkew(frames(10, -1500)), now)).toBe(-1500);
  });

  it("says nothing while frames pass freshness, even with an offset above 1 s", () => {
    expect(consistentSkewMs(estimateSkew(frames(10, 2000)), now)).toBeNull();
    expect(consistentSkewMs(estimateSkew(frames(10, 300)), now)).toBeNull();
  });

  it("says nothing when frames are too few or have stopped arriving", () => {
    expect(consistentSkewMs(estimateSkew(frames(4, 4200)), now)).toBeNull();
    expect(consistentSkewMs(estimateSkew(frames(10, 4200, now - 3001)), now)).toBeNull();
  });

  it("says nothing when offsets scatter (late delivery, not a clock)", () => {
    const scattered = frames(10, 4200, now, 5, (i) => (i % 2 ? 2000 : -2000));
    expect(consistentSkewMs(estimateSkew(scattered), now)).toBeNull();
  });
});

describe("createSkewTracker", () => {
  it("keeps the latest frames within the window and age limit", () => {
    const tracker = createSkewTracker(10, 15_000);
    for (const s of frames(30, 4200)) tracker.add(s.sourceMs, s.receivedAt);
    tracker.add(Number.NaN, 100_000);
    expect(tracker.estimate(100_000).samples).toBe(10);
    expect(consistentSkewMs(tracker.estimate(100_000), 100_000)).toBe(4200);
    expect(tracker.estimate(116_000).samples).toBe(0);
    tracker.add(1, 2);
    tracker.reset();
    expect(tracker.estimate(2).samples).toBe(0);
  });
});
