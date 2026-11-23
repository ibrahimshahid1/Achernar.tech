import { describe, expect, it } from "vitest";
import type { CocStatus } from "@/api/coc";
import { mapCocStatus, shadowTag } from "./mapCoc";
import { chip } from "./testing";

describe("COC status (plan 4.3, COC status row)", () => {
  it.each<[string, Pick<CocStatus, "status" | "reason">, string, string]>([
    ["ready", { status: "ready", reason: null }, "standby", "Ready (shadow)"],
    ["disabled", { status: "disabled", reason: "Enable shadow inference to inspect preview frames" }, "off", "Inference off"],
    [
      "waiting_for_frame",
      { status: "waiting_for_frame", reason: "Connect a camera and start rendered RGB live view" },
      "active",
      "Waiting for frame · Connect a camera and start rendered RGB live view",
    ],
    ["waiting_for_frame without a reason", { status: "waiting_for_frame", reason: null }, "active", "Waiting for frame"],
    ["unavailable", { status: "unavailable", reason: "teacher model failed to load" }, "unsupported", "Unavailable: teacher model failed to load"],
    ["unavailable without a reason", { status: "unavailable", reason: null }, "unsupported", "Unavailable"],
    ["unrecognised", { status: "warming_up", reason: null }, "unknown", "COC status not recognised: warming_up"],
  ])("%s", (_name, input, level, text) => {
    expect(chip(mapCocStatus(input))).toEqual([level, text]);
  });
});

describe("Shadow automation tag (plan 4.3, 'Shadow only' row; 4.2 rule 6)", () => {
  it.each<[string, { shadow_only?: unknown } | null, string | null]>([
    ["shadow_only true", { shadow_only: true }, "SHADOW"],
    ["shadow_only false", { shadow_only: false }, null],
    ["shadow_only missing", {}, null],
    ["shadow_only truthy but not true", { shadow_only: "true" }, null],
    ["no status", null, null],
  ])("%s", (_name, contract, label) => {
    const tag = shadowTag(contract);
    expect(tag?.label ?? null).toBe(label);
    // A tag, not a severity: it never carries a level.
    expect(tag === null || !("level" in tag)).toBe(true);
  });
});
