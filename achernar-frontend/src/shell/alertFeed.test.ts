import { describe, expect, it } from "vitest";
import { deriveAlerts, emptyAlertState, heldSources, suppressedClasses, syncAlerts } from "@/lib/alerts";
import { createCommandStore } from "@/lib/commands/lifecycle";
import type { SessionCapture } from "@/lib/captures/sessionCaptures";
import type { EquipmentState } from "@/types/achernar";
import { EMPTY_SESSION_FACTS, buildAlertInputs, trackSession, type FeedSources, type SessionFacts } from "./alertFeed";

const T0 = Date.UTC(2026, 10, 23, 3, 0, 0);

function status(patch: Partial<EquipmentState> = {}): EquipmentState {
  return { connected: true, daemon_connected: true, camera: null, mount: null, focuser: null, device_health: {}, ...patch };
}

const MOVING_FOCUSER = status({
  focuser: { connected: true, moving: true, position: 1200 },
  device_health: { focuser: { connected: true, status: "connected" } },
});

const LOST_FOCUSER = status({
  focuser: { connected: false, moving: null, position: null },
  device_health: { focuser: { connected: false, status: "disconnected", last_error: "serial port closed", last_checked_at: new Date(T0 + 5000).toISOString() } },
});

function sources(patch: Partial<FeedSources> = {}): FeedSources {
  return {
    data: undefined,
    preview: { subscribers: 0, waitingSince: null, lastFreshFrameAt: null, consistentSkewMs: null },
    measurementsUrl: "ws://127.0.0.1:3030/ws/telemetry",
    feedSince: T0,
    lastObservationAt: null,
    reconnect: null,
    records: [],
    actionLabel: () => undefined,
    captures: [],
    ...patch,
  };
}

function track(...steps: Array<[EquipmentState | undefined, number]>): SessionFacts {
  let facts = EMPTY_SESSION_FACTS;
  for (const [data, at] of steps) facts = trackSession(facts, { data, fetchedAt: data ? at : 0 }, at);
  return facts;
}

describe("trackSession: the facts only this page session knows", () => {
  it("records the first Live, the activity at the last fresh status and devices seen connected", () => {
    const facts = track([MOVING_FOCUSER, T0]);
    expect(facts.lastFreshAt).toBe(T0);
    expect(facts.activityAtLastFresh).toBe("motion");
    expect(facts.connected.focuser).toBe(true);
    expect(facts.activity.focuser).toBe("moving");
    expect(facts.configured.focuser).toBe(true);
    expect(facts.configured.mount).toBe(false);
  });

  it("does not count the daemon's placeholder health entries as configured devices", () => {
    // The daemon's idle shape (recorded): an entry for every kind, nothing connected.
    const idle = { connected: false, connection_id: null, failure_class: null, last_checked_at: null, last_error: null, probe_supported: null, reason: null, state: null, status: "disconnected" };
    const data = {
      camera: null, mount: null, focuser: null, filter_wheel: null, guider: null, guiding: null,
      device_health: { camera: idle, mount: idle, focuser: idle, filter_wheel: idle, guider: idle },
    } as unknown as EquipmentState;
    const facts = track([data, T0]);
    expect(facts.configured).toMatchObject({ camera: false, mount: false, focuser: false, filter_wheel: false });
    // A probe or an error is evidence of a configured device.
    const probed = { ...data, device_health: { ...(data.device_health as object), mount: { ...idle, last_checked_at: "2026-11-24T00:00:00Z", last_error: "timed out" } } } as unknown as EquipmentState;
    expect(track([probed, T0]).configured.mount).toBe(true);
  });

  it("holds every fact while there is no fresh status", () => {
    const before = track([MOVING_FOCUSER, T0]);
    expect(trackSession(before, { data: undefined, fetchedAt: T0 }, T0 + 9000)).toBe(before);
  });

  it("keeps what a device was doing when last seen connected, through its loss", () => {
    const facts = track([MOVING_FOCUSER, T0], [LOST_FOCUSER, T0 + 5000]);
    expect(facts.connected.focuser).toBe(true);
    expect(facts.activity.focuser).toBe("moving");
    expect(facts.activityAtLastFresh).toBeNull();
  });

  it("returns the same object when nothing changed", () => {
    const a = track([status(), T0]);
    expect(trackSession(a, { data: status(), fetchedAt: T0 }, T0)).toBe(a);
  });

  it("notes when live view turned on and forgets it when it turns off", () => {
    const on = status({ camera: { connected: true, streaming: true, status: "streaming", cooling: false, temperature: null } });
    const off = status({ camera: { connected: true, streaming: false, status: "idle", cooling: false, temperature: null } });
    const facts = track([off, T0], [on, T0 + 1000], [on, T0 + 2000]);
    expect(facts.liveViewSince).toBe(T0 + 1000);
    expect(track([on, T0], [off, T0 + 1000]).liveViewSince).toBeNull();
  });
});

describe("buildAlertInputs feeds deriveAlerts (plan 4.7)", () => {
  it("link lost during motion is Critical once the link was Live", () => {
    const facts = track([MOVING_FOCUSER, T0]);
    const inputs = buildAlertInputs(sources(), facts, T0 + 5000);
    const alerts = deriveAlerts(inputs, T0 + 5000);
    expect(alerts.map((a) => [a.key, a.severity, a.title])).toEqual([["link.lost", "critical", "Link lost during motion"]]);
    // Never reached: no alert, the chip says "Not connected".
    expect(deriveAlerts(buildAlertInputs(sources(), EMPTY_SESSION_FACTS, T0 + 60_000), T0 + 60_000)).toEqual([]);
  });

  it("holds device, camera, preview and measurement alerts without a fresh status", () => {
    const facts = track([MOVING_FOCUSER, T0]);
    const inputs = buildAlertInputs(sources(), facts, T0 + 5000);
    expect(heldSources(inputs).sort()).toEqual(["camera", "clock", "device", "measurement", "preview"]);
  });

  it("a focuser lost while moving is Critical, with its last error", () => {
    const facts = track([MOVING_FOCUSER, T0], [LOST_FOCUSER, T0 + 5000]);
    const now = T0 + 5000;
    const alerts = deriveAlerts(buildAlertInputs(sources({ data: LOST_FOCUSER }), facts, now), now);
    const lost = alerts.find((a) => a.key === "device.lost:focuser");
    expect(lost).toMatchObject({ severity: "critical", title: "Focuser lost while moving", evidence: "Lost: serial port closed" });
  });

  it("a device never seen connected in this session raises nothing", () => {
    const facts = track([LOST_FOCUSER, T0]);
    const alerts = deriveAlerts(buildAlertInputs(sources({ data: LOST_FOCUSER }), facts, T0), T0);
    expect(alerts.filter((a) => a.source === "device")).toEqual([]);
  });

  it("no preview frames: alerts only while a viewer subscribes; without one the alert holds", () => {
    const streaming = status({ camera: { connected: true, streaming: true, status: "streaming", cooling: false, temperature: null, connection_id: "c1" } });
    const facts = track([streaming, T0]);
    const now = T0 + 12_000;
    const watching = sources({ data: streaming, preview: { subscribers: 1, waitingSince: T0, lastFreshFrameAt: null, consistentSkewMs: null } });
    expect(deriveAlerts(buildAlertInputs(watching, facts, now), now).map((a) => a.key)).toContain("preview.no-frames");
    const away = buildAlertInputs(sources({ data: streaming }), facts, now);
    expect(away.preview).toBeNull();
    expect(heldSources(away)).toContain("preview");
  });

  it("measurements unreachable over the relay: no alert, and the class says why it is quiet", () => {
    const streaming = status({ camera: { connected: true, streaming: true, status: "streaming", cooling: false, temperature: null } });
    const facts = track([streaming, T0]);
    const inputs = buildAlertInputs(sources({ data: streaming, measurementsUrl: null }), facts, T0 + 30_000);
    expect(deriveAlerts(inputs, T0 + 30_000).filter((a) => a.source === "measurement")).toEqual([]);
    expect(suppressedClasses(inputs)).toEqual(expect.arrayContaining([
      { class: "measurement", text: "Measurement alerts: not reachable over the relay" },
      { class: "mount", text: "Mount alerts: no mount configured" },
    ]));
  });

  it("measurement stale after 10 s of live view with nothing received", () => {
    const streaming = status({ camera: { connected: true, streaming: true, status: "streaming", cooling: false, temperature: null } });
    const facts = track([streaming, T0]);
    const now = T0 + 11_000;
    const alerts = deriveAlerts(buildAlertInputs(sources({ data: streaming, feedSince: T0 - 60_000 }), facts, now), now);
    expect(alerts.map((a) => a.key)).toContain("measurement.stale");
    const received = deriveAlerts(buildAlertInputs(sources({ data: streaming, lastObservationAt: now - 1000 }), facts, now), now);
    expect(received.map((a) => a.key)).not.toContain("measurement.stale");
  });

  it("reconnect required from activity error with a live connection id", () => {
    const errored = status({ camera: { connected: true, status: "error", last_error: "PTP timeout", connection_id: "c7", cooling: false, temperature: null } });
    const facts = track([errored, T0]);
    const alerts = deriveAlerts(buildAlertInputs(sources({ data: errored }), facts, T0), T0);
    expect(alerts).toEqual([expect.objectContaining({ key: "camera.reconnect-required:c7", severity: "serious", evidence: "PTP timeout" })]);
    expect(alerts[0].action?.id).toBe("reconnect-camera");
  });

  it("terminal Rejected and Indeterminate command records become latched alerts with the lifecycle words", () => {
    let t = T0;
    const store = createCommandStore({ now: () => t });
    const begun = store.getState().begin({ action: "camera.start_stream", target: "camera" });
    if (!begun.ok) throw new Error("begin");
    store.getState().dispatch(begun.id, {
      type: "outcome",
      classification: { state: "rejected", error: { code: "camera_busy", message: "camera is busy", plain: "Camera busy with another operation", status: 409, transport: "direct" } },
    });
    const live = store.getState().begin({ action: "camera.capture", target: "camera" });
    if (!live.ok) throw new Error("begin");
    t += 1000;
    const records = store.getState().order.map((id) => store.getState().records[id]);
    const inputs = buildAlertInputs(sources({ records, actionLabel: (a) => (a === "camera.start_stream" ? "Start live view" : undefined) }), EMPTY_SESSION_FACTS, t);
    expect(inputs.commands).toHaveLength(1);
    const [alert] = deriveAlerts(inputs, t);
    expect(alert).toMatchObject({ key: `command:${begun.id}`, severity: "serious", title: "Rejected: Start live view", latched: true });
    expect(alert.evidence).toContain("Rejected: camera_busy");
  });

  it("capture warnings from this page's captures", () => {
    const capture = { id: "f1", at: T0, requestedExposure: 30, result: { id: "f1", metadata: { warnings: ["Exposure 30 s is not on the shutter ladder"] } } } as unknown as SessionCapture;
    const alerts = deriveAlerts(buildAlertInputs(sources({ captures: [capture] }), EMPTY_SESSION_FACTS, T0), T0);
    expect(alerts).toEqual([expect.objectContaining({ key: "capture.warnings:f1", severity: "caution", title: "Capture warning" })]);
  });

  it("clock skew only while a viewer measures it", () => {
    const facts = track([status(), T0]);
    const skewed = sources({ data: status(), preview: { subscribers: 1, waitingSince: T0, lastFreshFrameAt: T0, consistentSkewMs: 4200 } });
    const alerts = deriveAlerts(buildAlertInputs(skewed, facts, T0), T0);
    expect(alerts).toEqual([expect.objectContaining({ key: "clock.skew", evidence: expect.stringContaining("4.2 s off") })]);
    expect(buildAlertInputs(sources({ data: status() }), facts, T0).clock).toBeNull();
  });

  it("a whole session: lost link raises once, clears on return, and the store keeps it until acknowledged", () => {
    let facts = track([status(), T0]);
    let state = emptyAlertState();
    const at = (ms: number, data?: EquipmentState) => {
      facts = trackSession(facts, { data, fetchedAt: data ? ms : 0 }, ms);
      const inputs = buildAlertInputs(sources({ data }), facts, ms);
      state = syncAlerts(state, deriveAlerts(inputs, ms), ms, heldSources(inputs));
    };
    at(T0 + 3000);
    expect(state.entries["link.lost"]).toBeUndefined();
    at(T0 + 4500);
    expect(state.entries["link.lost"]?.state).toBe("active-unacknowledged");
    at(T0 + 6000, status());
    expect(state.entries["link.lost"]?.state).toBe("cleared-unacknowledged");
  });
});
