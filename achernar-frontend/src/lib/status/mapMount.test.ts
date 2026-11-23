import { describe, expect, it } from "vitest";
import { mapMountPark, mapMountTracking } from "./mapMount";
import { chip } from "./testing";

describe("mount tracking (plan 4.3, mount row)", () => {
  it.each<[boolean | null | undefined, string, string]>([
    [null, "unknown", "Tracking unknown"],
    [undefined, "unknown", "Tracking unknown"],
    [true, "active", "Tracking"],
    [false, "standby", "Tracking off"],
  ])("tracking=%s", (tracking, level, text) => {
    expect(chip(mapMountTracking(tracking))).toEqual([level, text]);
  });
});

describe("mount park state (plan 4.3, mount row)", () => {
  it.each<[boolean | null | undefined, string, string]>([
    [null, "unknown", "Park state unknown"],
    [undefined, "unknown", "Park state unknown"],
    [true, "standby", "Parked"],
    [false, "standby", "Unparked"],
  ])("parked=%s", (parked, level, text) => {
    expect(chip(mapMountPark(parked))).toEqual([level, text]);
  });
});
