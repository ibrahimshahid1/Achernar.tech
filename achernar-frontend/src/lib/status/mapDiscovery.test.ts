import { describe, expect, it } from "vitest";
import type { DeviceDiscoveryProbe, DiscoveryProbe } from "@/api/achernar";
import { mapAuxiliaryProbe, mapCameraProbe } from "./mapDiscovery";
import { chip } from "./testing";

describe("camera probe (plan 4.3, camera probe row)", () => {
  const probe = (status: DiscoveryProbe["status"], device_count = 0, detail?: string) => ({ status, device_count, detail });

  it.each<[string, ReturnType<typeof probe>, string, string]>([
    ["found", probe("found", 2), "standby", "Found 2"],
    ["empty", probe("empty"), "off", "None found"],
    ["not_compiled", probe("not_compiled"), "unsupported", "Not in this daemon build"],
    ["failed", probe("failed", 0, "libgphoto2 port busy"), "caution", "Probe failed: libgphoto2 port busy"],
    ["failed without detail", probe("failed"), "caution", "Probe failed"],
    ["timeout", probe("timeout"), "caution", "Probe timed out"],
    ["skipped", probe("skipped", 0, "camera already connected"), "off", "Skipped: camera already connected"],
    ["skipped without detail", probe("skipped"), "off", "Skipped"],
  ])("%s", (_name, input, level, text) => {
    expect(chip(mapCameraProbe(input))).toEqual([level, text]);
  });
});

describe("auxiliary probe (plan 4.3, auxiliary probe row)", () => {
  const probe = (status: string, driver_id = "alpaca", detail?: string): Pick<DeviceDiscoveryProbe, "status" | "driver_id" | "detail"> => ({
    status,
    driver_id,
    detail,
  });

  it.each<[string, ReturnType<typeof probe>, string, string]>([
    ["reported", probe("reported"), "standby", "Reported by server, not verified present"],
    ["empty", probe("empty"), "off", "Server lists none"],
    ["failed", probe("failed", "alpaca", "connection refused"), "caution", "Failed: connection refused"],
    ["manual_required (Alpaca, no URL)", probe("manual_required"), "not-configured", "Manual setup (INDI/serial)"],
    ["manual_required (PHD2 guider)", probe("manual_required", "phd2"), "not-configured", "Manual setup (PHD2 host:port)"],
    ["unavailable", probe("unavailable"), "unsupported", "Unavailable in this daemon build"],
    ["unrecognised", probe("exploded"), "unknown", "Probe status not recognised: exploded"],
  ])("%s", (_name, input, level, text) => {
    expect(chip(mapAuxiliaryProbe(input))).toEqual([level, text]);
  });
});
