import { describe, expect, it } from "vitest";
import type { GuidingBlock } from "@/types/achernar";
import { mapGuider } from "./mapGuider";
import { chip } from "./testing";

describe("guider (plan 4.3, guiding row)", () => {
  const block = (patch: Partial<GuidingBlock>): GuidingBlock => ({ connected: true, ...patch });

  it.each<[string, GuidingBlock | null | undefined, string, string]>([
    ["guiding: null", null, "not-configured", "No guider"],
    ["guiding: absent", undefined, "not-configured", "No guider"],
    ["block not connected", block({ connected: false }), "off", "Disconnected"],
    ["guiding", block({ state: "guiding" }), "active", "Guiding"],
    ["calibrating", block({ state: "calibrating" }), "active", "Calibrating"],
    ["looping", block({ state: "looping" }), "active", "Looping exposures"],
    ["selected", block({ state: "selected" }), "standby", "Star selected"],
    ["paused", block({ state: "paused" }), "standby", "Paused"],
    ["stopped", block({ state: "stopped" }), "standby", "Stopped"],
    ["lost_lock", block({ state: "lost_lock" }), "serious", "Star lost"],
    ["unknown", block({ state: "unknown" }), "unknown", "Guider state unknown"],
    ["state null", block({ state: null }), "unknown", "Guider state unknown"],
  ])("%s", (_name, input, level, text) => {
    expect(chip(mapGuider(input))).toEqual([level, text]);
  });
});
