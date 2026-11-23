import { describe, expect, it } from "vitest";
import { mapDrift, mapDriftAdvice, type DriftResponse } from "./mapDrift";
import { chip } from "./testing";

const NO_THERMOMETER =
  "No temperature reading, and drift is predicted from temperature. Attach a focuser or environment sensor that reports one.";

describe("drift estimator (plan 4.3, drift row)", () => {
  it.each<[string, DriftResponse, string, string]>([
    ["disabled", { status: "disabled", detail: "Focus drift forecasting is off." }, "off", "Disabled in configuration"],
    [
      "uninitialized: the daemon's own detail is not shown",
      { status: "uninitialized", detail: "The filter has not seen enough measured focus positions yet. It learns from verified autofocus runs; run one or two more.", update_count: 0 },
      "off",
      "Not learning: this build does not feed autofocus results to the estimator",
    ],
    ["unavailable: the R50 has no thermometer", { status: "unavailable", detail: NO_THERMOMETER, update_count: 0 }, "unknown", `Unavailable: ${NO_THERMOMETER}`],
    ["ok", { status: "ok", update_count: 12 }, "normal", "Estimating · restored model, 12 updates"],
    ["ok, one update", { status: "ok", update_count: 1 }, "normal", "Estimating · restored model, 1 update"],
    ["unrecognised", { status: "learning" }, "unknown", "Drift status not recognised: learning"],
  ])("%s", (_name, input, level, text) => {
    expect(chip(mapDrift(input))).toEqual([level, text]);
  });
});

describe("drift advice, a separate chip (plan 4.3, drift row)", () => {
  const ok = (patch: Partial<DriftResponse>): DriftResponse => ({ status: "ok", update_count: 12, ...patch });

  it.each<[string, DriftResponse, [string, string] | null]>([
    ["refocus recommended", ok({ advice: { status: "available", threshold_steps: 40 }, refocus_recommended: true }), ["caution", "Refocus advised"]],
    ["within threshold", ok({ advice: { status: "available", threshold_steps: 40 }, refocus_recommended: false }), ["normal", "No refocus advised"]],
    [
      "threshold unknown, with advice_detail",
      ok({ advice: { status: "threshold_unknown" }, refocus_recommended: null, advice_detail: "Refocus advice unavailable: no refocus threshold." }),
      ["unknown", "Advice unavailable: Refocus advice unavailable: no refocus threshold."],
    ],
    ["threshold unknown, no detail", ok({ advice: { status: "threshold_unknown" } }), ["unknown", "Advice unavailable"]],
    ["available but no decision", ok({ advice: { status: "available" }, refocus_recommended: null }), ["unknown", "Advice unavailable"]],
    ["no estimate: disabled", { status: "disabled" }, null],
    ["no estimate: uninitialized", { status: "uninitialized" }, null],
    ["no estimate: unavailable", { status: "unavailable", detail: NO_THERMOMETER }, null],
  ])("%s", (_name, input, expected) => {
    const view = mapDriftAdvice(input);
    expect(view === null ? null : chip(view)).toEqual(expected);
  });
});
