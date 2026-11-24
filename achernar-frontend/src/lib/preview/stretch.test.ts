import { describe, expect, it } from "vitest";
import {
  applyStretch,
  BoostEstimator,
  boostParams,
  MAD_TO_SIGMA,
  mtf,
  SAMPLE_INTERVAL_MS,
  sampleStats,
  SHADOW_CLIP_MADN,
  smoothStats,
  TARGET_BACKGROUND,
} from "./stretch";

/** An RGBA buffer of grey values. */
function grey(values: number[], width = values.length, height = 1): Uint8ClampedArray {
  const data = new Uint8ClampedArray(width * height * 4);
  values.forEach((v, i) => {
    data.set([v, v, v, 255], i * 4);
  });
  return data;
}

describe("Boost stretch (plan 6.1.2)", () => {
  it("the midtone transfer function maps 0, m and 1 to 0, 0.5 and 1", () => {
    expect(mtf(0.3, 0)).toBe(0);
    expect(mtf(0.3, 1)).toBe(1);
    expect(mtf(0.3, 0.3)).toBeCloseTo(0.5, 9);
    expect(mtf(0.5, 0.2)).toBeCloseTo(0.2, 9);
  });

  it("takes linked median and MAD over R, G and B of a 1:step sample", () => {
    const stats = sampleStats(grey([10, 20, 30, 40, 50]), 5, 1);
    expect(stats?.median).toBeCloseTo(30 / 255, 9);
    expect(stats?.mad).toBeCloseTo(10 / 255, 9);
    expect(stats?.n).toBe(15);
    // Every 6th pixel in x and y: of a 12×12 frame, pixels (0|6, 0|6).
    const big = new Uint8ClampedArray(12 * 12 * 4).fill(200);
    for (const [x, y] of [[0, 0], [6, 0], [0, 6], [6, 6]]) big.set([7, 7, 7, 255], (y * 12 + x) * 4);
    expect(sampleStats(big, 12, 12, 6)?.median).toBeCloseTo(7 / 255, 9);
  });

  it("clips shadows at median − 2.8 × 1.4826 × MAD and puts the background at 0.25", () => {
    const stats = { median: 0.1, mad: 0.01, min: 0, max: 1, n: 300 };
    const params = boostParams(stats)!;
    const black = 0.1 + SHADOW_CLIP_MADN * MAD_TO_SIGMA * 0.01;
    expect(params.black).toBeCloseTo(black, 9);
    expect(params.white).toBe(1);
    expect(applyStretch(0.1, params)).toBeCloseTo(TARGET_BACKGROUND, 9);
  });

  it("skips the clip when the MAD is degenerate", () => {
    const params = boostParams({ median: 0.05, mad: 0, min: 0.05, max: 0.9, n: 300 })!;
    expect(params.black).toBe(0);
    expect(applyStretch(0.05, params)).toBeCloseTo(TARGET_BACKGROUND, 9);
  });

  it("has no parameters for a frame with no signal range", () => {
    expect(boostParams({ median: 0.4, mad: 0, min: 0.4, max: 0.4, n: 300 })).toBeNull();
    expect(boostParams({ median: 0, mad: 0, min: 0, max: 0.8, n: 300 })).toBeNull();
    expect(boostParams(null)).toBeNull();
  });

  it("smooths the statistics with α = 0.3", () => {
    const a = { median: 0.1, mad: 0.02, min: 0, max: 1, n: 3 };
    const b = { median: 0.2, mad: 0.04, min: 0, max: 1, n: 3 };
    const s = smoothStats(a, b);
    expect(s.median).toBeCloseTo(0.13, 9);
    expect(s.mad).toBeCloseTo(0.026, 9);
    expect(smoothStats(null, b)).toBe(b);
  });

  it("samples at most once a second and reports a frame with no range", () => {
    const estimator = new BoostEstimator();
    expect(estimator.status()).toBeNull();
    expect(estimator.due(0)).toBe(true);
    estimator.update({ median: 0.1, mad: 0.01, min: 0, max: 1, n: 3 }, 0);
    expect(estimator.status()).toBe("ok");
    expect(estimator.due(SAMPLE_INTERVAL_MS - 1)).toBe(false);
    expect(estimator.due(SAMPLE_INTERVAL_MS)).toBe(true);
    estimator.update({ median: 0.5, mad: 0, min: 0.5, max: 0.5, n: 3 }, SAMPLE_INTERVAL_MS);
    expect(estimator.status()).toBe("no-range");
    expect(estimator.params()).toBeNull();
    estimator.reset();
    expect(estimator.status()).toBeNull();
  });
});
