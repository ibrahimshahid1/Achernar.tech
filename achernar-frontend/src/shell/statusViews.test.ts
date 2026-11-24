import { describe, expect, it } from "vitest";
import { NARROW_NBSP } from "@/lib/format";
import type { EquipmentState } from "@/types/achernar";
import { EMPTY_SESSION_FACTS, trackSession } from "./alertFeed";
import { activitySentence, deviceView, linkView, measurementView, rigTransport } from "./statusViews";

const T0 = Date.UTC(2026, 10, 23, 3, 0, 0);
const NO_PREVIEW = { subscribers: 0, fps: null, lastFreshFrameAt: null };

function status(patch: Partial<EquipmentState> = {}): EquipmentState {
  return { connected: true, daemon_connected: true, camera: null, mount: null, focuser: null, ...patch };
}

const R50 = { name: "Canon EOS R50", connected: true, cooling: false, temperature: null } as const;

describe("linkView (plan 4.3)", () => {
  it("qualifies Live and Stale with the object", () => {
    const fresh = linkView({ now: T0 + 400, data: status(), fetchedAt: T0, failed: false, lastGood: status() }, EMPTY_SESSION_FACTS);
    expect(fresh).toEqual({ level: "normal", label: "Link live", age: 400 });
    const facts = trackSession(EMPTY_SESSION_FACTS, { data: status(), fetchedAt: T0 }, T0);
    const stale = linkView({ now: T0 + 6000, data: undefined, fetchedAt: T0, failed: false, lastGood: status() }, facts);
    expect(stale).toMatchObject({ level: "caution", label: "Link stale" });
  });

  it("is Not connected when this page never reached the daemon, and Link lost after it did", () => {
    expect(linkView({ now: T0, data: undefined, fetchedAt: 0, failed: true, lastGood: undefined }, EMPTY_SESSION_FACTS))
      .toEqual({ level: "off", label: "Not connected" });
    const moving = status({ focuser: { connected: true, moving: true, position: 1 } });
    const facts = trackSession(EMPTY_SESSION_FACTS, { data: moving, fetchedAt: T0 }, T0);
    expect(linkView({ now: T0 + 42_000, data: undefined, fetchedAt: T0, failed: true, lastGood: moving }, facts))
      .toMatchObject({ level: "critical", label: "Link lost during motion", detail: "00:42" });
  });

  it("the relay saying no daemon is connected counts as a failure", () => {
    const relayed = status({ daemon_connected: false });
    expect(linkView({ now: T0, data: undefined, fetchedAt: T0, failed: false, lastGood: relayed }, EMPTY_SESSION_FACTS).label).toBe("Not connected");
  });
});

describe("rigTransport (plan 5.4 item 3)", () => {
  it("names the path, mixed when measurements go direct", () => {
    expect(rigTransport("direct", "ws://x")).toBe("Direct");
    expect(rigTransport("relay", null)).toBe("Via relay");
    expect(rigTransport("relay", "ws://127.0.0.1:3030/ws/telemetry")).toBe("Via relay · measurements direct");
    expect(rigTransport("relay", "ws://127.0.0.1:3030/ws/telemetry", true)).toBe("Via relay");
  });
});

describe("activitySentence (plan 5.4 item 5)", () => {
  it("is null without a fresh status", () => {
    expect(activitySentence({ data: undefined, captureProgress: null, preview: NO_PREVIEW, now: T0 })).toBeNull();
  });

  it("names live view and the camera, and adds frame arrival only while a viewer subscribes", () => {
    const streaming = status({ camera: { ...R50, streaming: true, status: "streaming" } });
    expect(activitySentence({ data: streaming, captureProgress: null, preview: NO_PREVIEW, now: T0 })).toBe("Live view on · Canon EOS R50");
    expect(activitySentence({ data: streaming, captureProgress: null, preview: { subscribers: 1, fps: 29.12, lastFreshFrameAt: T0 - 100 }, now: T0 }))
      .toBe(`Live view on · Canon EOS R50 · receiving 29.1${NARROW_NBSP}fps`);
    // A stalled stream does not claim to be receiving.
    expect(activitySentence({ data: streaming, captureProgress: null, preview: { subscribers: 1, fps: 29, lastFreshFrameAt: T0 - 5000 }, now: T0 }))
      .toBe("Live view on · Canon EOS R50");
  });

  it("prefers the capture's honest progress words, which carry the requested duration", () => {
    const exposing = status({ camera: { ...R50, status: "exposing", exposing: true, progress: 0.35 } });
    expect(activitySentence({ data: exposing, captureProgress: "Exposing · est. 42 of 120 s", preview: NO_PREVIEW, now: T0 }))
      .toBe("Exposing · est. 42 of 120 s");
  });

  it("says what else is moving", () => {
    const busy = status({
      camera: { ...R50, status: "idle" },
      mount: { connected: true, tracking: true, ra: 1, dec: 1, slewing: true },
      focuser: { connected: true, moving: true, position: 10 },
    });
    expect(activitySentence({ data: busy, captureProgress: null, preview: NO_PREVIEW, now: T0 }))
      .toBe("Camera idle · Canon EOS R50 · Mount slewing · Focuser moving");
    expect(activitySentence({ data: status(), captureProgress: null, preview: NO_PREVIEW, now: T0 })).toBe("No camera connected");
  });
});

describe("deviceView (status bar)", () => {
  it("is Unknown without a fresh status, never the last value", () => {
    expect(deviceView("focuser", undefined, EMPTY_SESSION_FACTS)).toEqual({ level: "unknown", label: "Unknown" });
  });
  it("connected and idle is Standby, moving is Active", () => {
    expect(deviceView("focuser", status({ focuser: { connected: true, moving: false, position: 1 } }), EMPTY_SESSION_FACTS))
      .toEqual({ level: "standby", label: "Connected", detail: "idle" });
    expect(deviceView("mount", status({ mount: { connected: true, tracking: true, ra: 1, dec: 1, slewing: true } }), EMPTY_SESSION_FACTS))
      .toEqual({ level: "active", label: "Slewing" });
  });
});

describe("measurementView (plan 5.5)", () => {
  it("covers relay-only, reconnecting, unavailable and age", () => {
    expect(measurementView({ url: null, socketFresh: false, latest: null, receivedAt: null, now: T0 }).detail).toBe("not reachable over the relay");
    expect(measurementView({ url: "ws://x", socketFresh: false, latest: null, receivedAt: null, now: T0 }).label).toBe("Measurements reconnecting…");
    const unavailable = { status: "AnalysisUnavailable", analysisUnavailableReason: "preview format" } as never;
    expect(measurementView({ url: "ws://x", socketFresh: true, latest: unavailable, receivedAt: T0, now: T0 }).detail).toBe("unavailable: preview format");
    const valid = { status: "Valid", analysisUnavailableReason: null } as never;
    expect(measurementView({ url: "ws://x", socketFresh: true, latest: valid, receivedAt: T0 - 800, now: T0 })).toEqual({ level: "normal", label: "Measurements", age: 800 });
  });
});
