import { describe, expect, it } from "vitest";
import { evaluateRb2 } from "@/components/focus/rb2";
import { representativeFocusSamples } from "./focusRunModel";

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
