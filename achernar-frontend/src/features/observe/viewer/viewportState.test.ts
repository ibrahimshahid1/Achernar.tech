import { describe, expect, it } from "vitest";
import type { CameraFacts } from "@/lib/capabilities";
import type { EquipmentState } from "@/types/achernar";
import { NO_LINK_LABEL, selectViewportState, viewportBanners, type ViewportInput } from "./viewportState";

const NOW = Date.UTC(2026, 10, 24, 3, 0, 0);

const camera = (patch: Partial<CameraFacts> = {}): CameraFacts => ({
  connected: true,
  connectionId: "c1",
  activity: "streaming",
  streaming: true,
  exposing: false,
  lastError: null,
  reconnectRequired: false,
  ...patch,
});

const input = (patch: Partial<ViewportInput> = {}): ViewportInput => ({
  now: NOW,
  linkLive: true,
  camera: camera(),
  startInFlight: false,
  frameShown: false,
  frozen: false,
  waitingSince: NOW - 1000,
  lastFreshFrameAt: null,
  consistentSkewMs: null,
  ...patch,
});

describe("viewport states (plan 6.1.12)", () => {
  it("No daemon link: Unknown, no frame", () => {
    const s = selectViewportState(input({ linkLive: false, camera: null }));
    expect(s).toMatchObject({ id: "no-link", level: "unknown", label: "No daemon link: hardware state unknown", showFrame: false });
  });

  it("No daemon link but fresh frames: the frame, with the link band", () => {
    const s = selectViewportState(input({ linkLive: false, camera: null, frameShown: true }));
    expect(s.showFrame).toBe(true);
    expect(viewportBanners(s, undefined).map((b) => b.label)).toEqual([NO_LINK_LABEL]);
  });

  it("No camera: Off with Open Equipment", () => {
    const s = selectViewportState(input({ camera: camera({ connected: false, connectionId: null, activity: null, streaming: false }) }));
    expect(s).toMatchObject({ id: "no-camera", level: "off", label: "No camera connected", action: "open-equipment", showFrame: false });
  });

  it("Connected, live view off: Off with Start live view", () => {
    const s = selectViewportState(input({ camera: camera({ activity: "idle", streaming: false }) }));
    expect(s).toMatchObject({ id: "live-view-off", level: "off", label: "Live view off", action: "start-live-view" });
  });

  it("Starting: Active, while camera.start_stream is in flight", () => {
    const s = selectViewportState(input({ startInFlight: true, camera: camera({ activity: "idle", streaming: false }) }));
    expect(s).toMatchObject({ id: "starting", level: "active", label: "Starting live view…" });
  });

  it("Waiting for the first frame: Active, Caution after 3 s", () => {
    expect(selectViewportState(input({ waitingSince: NOW - 2000 }))).toMatchObject({ id: "waiting", level: "active", label: "Live view on: waiting for frames" });
    expect(selectViewportState(input({ waitingSince: NOW - 3500 }))).toMatchObject({ id: "waiting", level: "caution" });
  });

  it("Receiving: the frame", () => {
    expect(selectViewportState(input({ frameShown: true }))).toMatchObject({ id: "receiving", showFrame: true });
  });

  it("Frames stop: Caution 'No fresh frame for n s'", () => {
    const s = selectViewportState(input({ waitingSince: NOW - 20_000, lastFreshFrameAt: NOW - 4000 }));
    expect(s.id).toBe("no-fresh-frame");
    expect(s.level).toBe("caution");
    expect(s.label).toBe("No fresh frame for 4 s");
  });

  it("Steady clock offset: Caution with the offset and a Diagnostics link", () => {
    const s = selectViewportState(input({ consistentSkewMs: 4210 }));
    expect(s).toMatchObject({ id: "clock-skew", level: "caution", action: "diagnostics" });
    expect(s.label).toBe("Timestamps are 4.2 s off this device's clock");
    expect(s.note).toContain("Check time sync.");
  });

  it("Camera error: Serious with the daemon's error and Open Equipment", () => {
    const s = selectViewportState(input({ camera: camera({ activity: "error", connectionId: null, lastError: "USB timeout" }) }));
    expect(s).toMatchObject({ id: "camera-error", level: "serious", label: "Camera error: USB timeout", action: "open-equipment", showFrame: false });
  });

  it("Reconnect required: the last frame clears; Serious, pointing at the Camera tab", () => {
    const s = selectViewportState(
      input({ frameShown: true, frozen: true, camera: camera({ activity: "error", reconnectRequired: true, lastError: "PTP error" }) }),
    );
    expect(s).toMatchObject({
      id: "reconnect-required",
      level: "serious",
      label: "Stream state uncertain: reconnect required",
      detail: "PTP error",
      action: "camera-tab",
      showFrame: false,
    });
  });

  it("Display frozen: the held frame, even after the stream clears", () => {
    expect(selectViewportState(input({ frozen: true, frameShown: false }))).toMatchObject({ id: "frozen", showFrame: true });
  });

  it("Capture in progress: the frame continues with an Exposing band", () => {
    const status = { connected: true, camera: { connected: true, cooling: false, temperature: null, status: "exposing", progress: 0.3 } } as EquipmentState;
    const s = selectViewportState(input({ frameShown: true }));
    const bands = viewportBanners(s, status);
    expect(bands).toHaveLength(1);
    expect(bands[0]).toMatchObject({ key: "exposing", level: "active", label: "Exposing" });
  });
});
