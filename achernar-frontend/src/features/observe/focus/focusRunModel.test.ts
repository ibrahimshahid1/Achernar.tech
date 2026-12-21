import { describe, expect, it } from "vitest";
import { evaluateRb2 } from "@/components/focus/rb2";
import { parseFocusRun, representativeFocusSamples } from "./focusRunModel";

describe("fitted-position confidence interval", () => {
  const runWithInterval = (position_interval?: unknown) => parseFocusRun({
    run_id: "run",
    revision: 1,
    state: "Converged",
    samples_count: 0,
    samples: [],
    sweep_positions: [9900, 10000, 10100],
    fit: {
      method: "Hyperbola",
      optimal_position: 10025.5,
      predicted_hfr: 1.6,
      coefficients: [1.6, 0.015, 10025.5],
      position_interval,
    },
  });

  it("keeps the reported confidence level and fractional bounds", () => {
    const interval = { level: 0.95, lower: 10022.125, upper: 10029.75 };
    expect(runWithInterval(interval)?.fit?.positionInterval).toEqual(interval);
  });

  it.each([
    undefined,
    null,
    { level: 0.90, lower: 10022, upper: 10029 },
    { level: 0.95, lower: "10022", upper: 10029 },
    { level: 0.95, lower: 10022, upper: Infinity },
    { level: 0.95, lower: 10029, upper: 10022 },
    { level: 0.95, lower: 10025.5, upper: 10025.5 },
    { level: 0.95, lower: 10022, upper: 10023 },
  ])("keeps the fit and omits the absent or invalid interval %j", (interval) => {
    expect(runWithInterval(interval)?.fit).toMatchObject({
      position: 10025.5,
      positionInterval: null,
    });
  });
});

describe("RB-2 position measurements", () => {
  it("cannot pass an interior minimum with repeated exposures at just two positions", () => {
    const samples = representativeFocusSamples([
      { position: 100, hfr: 4.1, starCount: 18 },
      { position: 200, hfr: 2.0, starCount: 14 },
      { position: 100, hfr: 4.2, starCount: 14 },
      { position: 100, hfr: 8.8, starCount: 6 },
      { position: 200, hfr: 2.4, starCount: 20 },
      { position: 200, hfr: 2.2, starCount: 17 },
    ]);
    expect(samples).toEqual([
      { position: 100, hfr: 4.2, starCount: 14 },
      { position: 200, hfr: 2.2, starCount: 17 },
    ]);
    const verdict = evaluateRb2(samples, "running");
    expect(verdict.provisional).toBe(true);
    expect(verdict.criteria.map((criterion) => criterion.state)).toEqual(["pending", "pending", "pending", "pending"]);
  });

  it("uses both central exposures for an even group without inflating their star count", () => {
    expect(representativeFocusSamples([
      { position: 100, hfr: 3, starCount: 24 },
      { position: 100, hfr: 5, starCount: 7 },
    ])).toEqual([{ position: 100, hfr: 4, starCount: 7 }]);
  });
});
