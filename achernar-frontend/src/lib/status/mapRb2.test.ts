import { describe, expect, it } from "vitest";
import { evaluateRb2, type CriterionState } from "@/components/focus/rb2";
import { mapRb2Criterion, mapRb2Verdict } from "./mapRb2";
import { chip } from "./testing";

describe("RB-2 criterion (plan 4.3, RB-2 row)", () => {
  it.each<[CriterionState, boolean, string, string, boolean | undefined]>([
    ["pass", false, "normal", "Pass", undefined],
    ["fail", false, "serious", "Fail", undefined],
    ["pending", false, "unknown", "Pending: not yet determinable", undefined],
    ["pass", true, "normal", "Pass", true],
    ["fail", true, "serious", "Fail", true],
    ["pending", true, "unknown", "Pending: not yet determinable", true],
  ])("%s, provisional=%s", (state, provisional, level, text, tag) => {
    const result = mapRb2Criterion(state, provisional);
    expect(chip(result)).toEqual([level, text]);
    expect(result.provisional).toBe(tag);
  });
});

describe("RB-2 verdict roll-up", () => {
  const sample = (position: number, hfr: number, starCount: number) => ({ position, hfr, starCount });
  const clean = [sample(100, 4, 20), sample(200, 3, 20), sample(300, 2, 20), sample(400, 3, 20), sample(500, 4, 20)];

  it.each<[string, Parameters<typeof evaluateRb2>, string, string, boolean | undefined]>([
    ["all pass, run finished", [clean, "converged"], "normal", "Pass", undefined],
    ["minimum at the end fails", [clean.slice(0, 3), "converged"], "serious", "Fail", undefined],
    ["too few samples while sweeping", [clean.slice(0, 2), "running"], "unknown", "Pending: not yet determinable", true],
  ])("%s", (_name, args, level, text, tag) => {
    const result = mapRb2Verdict(evaluateRb2(...args));
    expect(chip(result)).toEqual([level, text]);
    expect(result.provisional).toBe(tag);
  });
});
