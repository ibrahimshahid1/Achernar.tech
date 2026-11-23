import { describe, expect, it } from "vitest";
import { mapPreview, type PreviewInput } from "./mapPreview";
import { chip } from "./testing";

const NOW = 1_800_000_000_000;

describe("preview stream state (plan 4.3, MjpegLiveView row)", () => {
  it.each<[string, PreviewInput, string, string]>([
    ["idle", { state: "idle", now: NOW }, "off", "Preview off"],
    ["connecting", { state: "connecting", now: NOW }, "active", "Connecting preview"],
    ["waiting, just started", { state: "waiting", now: NOW, lastFrameAt: NOW - 1_000 }, "active", "Waiting for frames"],
    ["waiting, exactly 3 s", { state: "waiting", now: NOW, lastFrameAt: NOW - 3_000 }, "active", "Waiting for frames"],
    ["waiting, no timestamp", { state: "waiting", now: NOW }, "active", "Waiting for frames"],
    ["waiting past 3 s", { state: "waiting", now: NOW, lastFrameAt: NOW - 6_400 }, "caution", "No fresh frame for 6 s"],
    ["waiting past a minute", { state: "waiting", now: NOW, lastFrameAt: NOW - 65_000 }, "caution", "No fresh frame for 1 min 5 s"],
    ["live with a rate", { state: "live", now: NOW, fps: 29.14 }, "normal", "Receiving · 29.1 fps"],
    ["live before a rate", { state: "live", now: NOW, fps: 0 }, "normal", "Receiving"],
    ["error with a message", { state: "error", now: NOW, message: "camera_busy" }, "serious", "Preview failed: camera_busy"],
    ["error without a message", { state: "error", now: NOW, message: "" }, "serious", "Preview failed"],
  ])("%s", (_name, input, level, text) => {
    expect(chip(mapPreview(input))).toEqual([level, text]);
  });
});
