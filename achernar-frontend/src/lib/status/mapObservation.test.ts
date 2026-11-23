import { describe, expect, it } from "vitest";
import { mapObservation, type ObservationInput } from "./mapObservation";
import { chip } from "./testing";

describe("observation status (plan 4.3, observation row; S5)", () => {
  it.each<[string, ObservationInput, string, string]>([
    ["Valid", { status: "Valid", starCount: 52, starCountUsed: 38 }, "normal", "Valid · 38 stars used"],
    ["Valid, one star", { status: "Valid", starCountUsed: 1 }, "normal", "Valid · 1 star used"],
    ["Valid, count missing", { status: "Valid" }, "normal", "Valid"],
    ["EmptyFrame", { status: "EmptyFrame", starCount: 0, starCountUsed: 0 }, "caution", "Empty frame"],
    [
      "AnalysisUnavailable, reason verbatim (S5 b)",
      { status: "AnalysisUnavailable", reason: "preview JPEG is not measured", starCount: 0, starCountUsed: 0 },
      "unknown",
      "Analysis unavailable: preview JPEG is not measured",
    ],
    ["AnalysisUnavailable without a reason", { status: "AnalysisUnavailable" }, "unknown", "Analysis unavailable"],
    ["NoSources", { status: "NoSources", starCount: 0 }, "caution", "No sources"],
    ["NoUsableStars", { status: "NoUsableStars", starCount: 14, starCountUsed: 0 }, "caution", "No usable stars (14 detected)"],
    ["NoUsableStars, count missing", { status: "NoUsableStars" }, "caution", "No usable stars"],
    ["BackgroundUnavailable (daemon only)", { status: "BackgroundUnavailable", reason: "no finite pixels" }, "unknown", "Background unavailable: no finite pixels"],
    ["DetectionUnavailable (daemon only)", { status: "DetectionUnavailable", reason: "noise unresolved" }, "unknown", "Detection unavailable: noise unresolved"],
    ["no observation (S5 c)", { status: null }, "unknown", "Not analysed"],
    ["unrecognised", { status: "Saturated" }, "unknown", "Observation status not recognised: Saturated"],
  ])("%s", (_name, input, level, text) => {
    expect(chip(mapObservation(input))).toEqual([level, text]);
  });

  it("never shows a placeholder count for a status that did not detect", () => {
    for (const status of ["EmptyFrame", "AnalysisUnavailable", "BackgroundUnavailable", "DetectionUnavailable", null]) {
      expect(chip(mapObservation({ status, starCount: 0, starCountUsed: 0 }))[1]).not.toMatch(/\b0\b/);
    }
  });
});
