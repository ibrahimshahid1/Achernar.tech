import { describe, expect, it } from "vitest";
import { timelineSegments, timelineWindow } from "./timelineModel";
import type { ActivityRow } from "./activityModel";

describe("timeline range and spans", () => {
  it("uses the later of page start and the requested trailing window", () => {
    const now = 7_200_000;
    expect(timelineWindow(now, 0, "1h")).toEqual({ from: 3_600_000, to: now });
    expect(timelineWindow(now, now - 5000, "15m")).toEqual({ from: now - 5000, to: now });
  });

  it("clips an in-progress exposure and respects the frozen timeline end", () => {
    const exposure: ActivityRow = {
      id: "exposure",
      at: 100,
      source: "Camera",
      device: "camera",
      action: "exposing",
      level: "active",
      label: "Exposing · est.",
      detail: null,
    };
    const idle: ActivityRow = { ...exposure, id: "idle", action: "idle", at: 280 };
    expect(timelineSegments([idle, exposure], "Camera", 200, 250)).toEqual([{ row: exposure, start: 200, end: 250 }]);
  });
});
