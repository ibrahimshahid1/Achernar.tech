import { describe, expect, it } from "vitest";
import type { EquipmentState } from "../types/achernar";
import {
  acknowledgeAlert,
  acknowledgeAll,
  activityInProgress,
  type AlertCondition,
  type AlertInputs,
  type AlertSeverity,
  type AlertState,
  bannerCandidates,
  type DeviceFacts,
  canShelve,
  createAlertStore,
  deriveAlerts,
  emptyAlertState,
  expireShelves,
  FLOOD_THRESHOLD,
  FLOOD_WINDOW_MS,
  heldSources,
  newAssertiveAlerts,
  selectAlertList,
  selectBanner,
  selectFlood,
  SHELF_DURATIONS,
  shelfOf,
  shelveAlert,
  suppressedClasses,
  syncAlerts,
  unacknowledgedCount,
  unshelveAlert,
} from "./alerts";

const T0 = 1_800_000_000_000;
const MIN = 60_000;

function cond(key: string, severity: AlertSeverity = "caution", overrides: Partial<AlertCondition> = {}): AlertCondition {
  return { key, severity, source: "preview", title: `Title ${key}`, since: T0, evidence: `Evidence ${key}`, ...overrides };
}

const liveLink = { everLive: true, lastFreshAt: T0, activityAtLastFresh: null };

function inputs(overrides: Partial<AlertInputs> = {}): AlertInputs {
  return { link: liveLink, ...overrides };
}

function keys(conditions: AlertCondition[]): string[] {
  return conditions.map((condition) => condition.key);
}

// ── Derivation, one block per row of the 4.7 table ───────────────────────

describe("deriveAlerts: daemon link lost", () => {
  it.each([
    ["never live in this page session", { everLive: false, lastFreshAt: null, activityAtLastFresh: null }, 60_000, null],
    ["fresh 4 s ago (the boundary itself)", liveLink, 4_000, null],
    ["no status for 4.001 s", liveLink, 4_001, ["serious", "Link lost"]],
    ["lost during an exposure", { ...liveLink, activityAtLastFresh: "exposure" }, 5_000, ["critical", "Link lost during exposure"]],
    ["lost during motion", { ...liveLink, activityAtLastFresh: "motion" }, 5_000, ["critical", "Link lost during motion"]],
    ["lost during a run", { ...liveLink, activityAtLastFresh: "run" }, 5_000, ["critical", "Link lost during a run"]],
  ] satisfies Array<[string, AlertInputs["link"], number, [AlertSeverity, string] | null]>)("%s", (_name, link, after, expected) => {
    const [alert] = deriveAlerts({ link }, T0 + after);
    if (expected === null) {
      expect(alert).toBeUndefined();
      return;
    }
    expect(alert).toMatchObject({ key: "link.lost", source: "link", severity: expected[0], title: expected[1], since: T0 + 4_000 });
  });
});

describe("deriveAlerts: device lost", () => {
  const focuser: DeviceFacts = { kind: "focuser", label: "Focuser", connectedThisSession: true, disconnected: true, lastError: "Alpaca timeout", lastCheckedAt: T0 - 500, activityWhenLost: null };

  it.each([
    ["disconnected with last_error after a connection", focuser, ["serious", "Focuser lost"]],
    ["lost while moving", { ...focuser, activityWhenLost: "moving" }, ["critical", "Focuser lost while moving"]],
    ["never connected in this page session", { ...focuser, connectedThisSession: false }, null],
    ["disconnected without last_error (an ordinary disconnect)", { ...focuser, lastError: null }, null],
    ["blank last_error", { ...focuser, lastError: "  " }, null],
    ["connected", { ...focuser, disconnected: false }, null],
  ] satisfies Array<[string, DeviceFacts, [AlertSeverity, string] | null]>)("%s", (_name, device, expected) => {
    const [alert] = deriveAlerts(inputs({ devices: [device] }), T0);
    if (expected === null) {
      expect(alert).toBeUndefined();
      return;
    }
    expect(alert).toMatchObject({
      key: "device.lost:focuser", source: "device", severity: expected[0], title: expected[1], since: T0 - 500, evidence: "Lost: Alpaca timeout",
    });
  });
});

describe("deriveAlerts: camera error and reconnect required", () => {
  it("raises Camera error for activity error without a live connection", () => {
    expect(deriveAlerts(inputs({ camera: { activity: "error", connectionId: null, lastError: "USB reset" } }), T0)).toEqual([
      expect.objectContaining({ key: "camera.error", severity: "serious", title: "Camera error", evidence: "USB reset", action: { id: "open-equipment", label: "Open Equipment" } }),
    ]);
  });

  it("raises only Reconnect required for activity error with a live connection id", () => {
    const alerts = deriveAlerts(inputs({ camera: { activity: "error", connectionId: "conn-1", lastError: "PTP timeout" } }), T0);
    expect(alerts).toEqual([
      expect.objectContaining({
        key: "camera.reconnect-required:conn-1", severity: "serious", source: "camera",
        title: "Stream state uncertain: reconnect required", evidence: "PTP timeout", action: { id: "reconnect-camera", label: "Reconnect" },
      }),
    ]);
  });

  it("raises Reconnect required for a 409 on this connection, from the time of the 409", () => {
    const camera = { activity: "idle", connectionId: "conn-1", lastError: null, reconnectRejection: { connectionId: "conn-1", at: T0 - 2_000, message: "Camera state is uncertain" } } as const;
    expect(deriveAlerts(inputs({ camera }), T0)).toEqual([
      expect.objectContaining({ key: "camera.reconnect-required:conn-1", since: T0 - 2_000, evidence: "Camera state is uncertain" }),
    ]);
  });

  it.each([
    ["the 409 was for the previous connection", { activity: "idle", connectionId: "conn-2", lastError: null, reconnectRejection: { connectionId: "conn-1", at: T0 } }],
    ["an idle camera", { activity: "idle", connectionId: "conn-1", lastError: null }],
    ["live view", { activity: "streaming", connectionId: "conn-1", lastError: null }],
  ] satisfies Array<[string, NonNullable<AlertInputs["camera"]>]>)("raises nothing for %s", (_name, camera) => {
    expect(deriveAlerts(inputs({ camera }), T0)).toEqual([]);
  });
});

describe("deriveAlerts: no preview frames", () => {
  it.each([
    ["live view off", { liveViewOn: false, waitingSince: T0 - 60_000, lastFreshFrameAt: null }, false],
    ["the last frame 10 s ago (boundary)", { liveViewOn: true, waitingSince: T0 - 60_000, lastFreshFrameAt: T0 - 10_000 }, false],
    ["the last frame 10.001 s ago", { liveViewOn: true, waitingSince: T0 - 60_000, lastFreshFrameAt: T0 - 10_001 }, true],
    ["waiting 11 s for the first frame", { liveViewOn: true, waitingSince: T0 - 11_000, lastFreshFrameAt: null }, true],
    ["an old frame, but the wait began 5 s ago", { liveViewOn: true, waitingSince: T0 - 5_000, lastFreshFrameAt: T0 - 60_000 }, false],
    ["nothing to measure from", { liveViewOn: true, waitingSince: null, lastFreshFrameAt: null }, false],
  ] satisfies Array<[string, NonNullable<AlertInputs["preview"]>, boolean]>)("%s", (_name, preview, alerts) => {
    expect(keys(deriveAlerts(inputs({ preview }), T0))).toEqual(alerts ? ["preview.no-frames"] : []);
  });

  it("dates the alert from the moment the 10 s passed", () => {
    const [alert] = deriveAlerts(inputs({ preview: { liveViewOn: true, waitingSince: T0 - 60_000, lastFreshFrameAt: T0 - 30_000 } }), T0);
    expect(alert).toMatchObject({ severity: "caution", title: "No preview frames", since: T0 - 20_000 });
  });
});

describe("deriveAlerts: measurement stale", () => {
  const base = { liveViewOn: true, reachable: true, waitingSince: T0 - 60_000, lastObservationAt: T0 - 11_000 };

  it.each([
    ["no observation for 11 s", base, true],
    ["live view off", { ...base, liveViewOn: false }, false],
    ["measurements not reachable (relay)", { ...base, reachable: false }, false],
    ["an AnalysisUnavailable observation 1 s ago still counts as fresh", { ...base, lastObservationAt: T0 - 1_000 }, false],
    ["exactly 10 s (boundary)", { ...base, lastObservationAt: T0 - 10_000 }, false],
  ] satisfies Array<[string, NonNullable<AlertInputs["measurements"]>, boolean]>)("%s", (_name, measurements, alerts) => {
    const derived = deriveAlerts(inputs({ measurements }), T0);
    expect(keys(derived)).toEqual(alerts ? ["measurement.stale"] : []);
    if (alerts) expect(derived[0]).toMatchObject({ severity: "caution", title: "Measurement stale" });
  });
});

describe("deriveAlerts: command outcomes and capture warnings (latched)", () => {
  it.each([
    ["rejected", { id: "c1", action: "camera.start_stream", label: "Start live view", outcome: "rejected", at: T0, detail: "camera_busy" }, "serious", "Rejected: Start live view", "camera_busy"],
    ["indeterminate", { id: "c2", action: "equipment.connect", outcome: "indeterminate", at: T0 }, "caution", "Indeterminate: equipment.connect", "No result arrived. The command may still be running; watching device state."],
    ["rejected without detail", { id: "c3", action: "mount.sync", outcome: "rejected", at: T0, detail: null }, "serious", "Rejected: mount.sync", "The daemon refused the command."],
  ] satisfies Array<[string, NonNullable<AlertInputs["commands"]>[number], AlertSeverity, string, string]>)("%s", (_name, command, severity, title, evidence) => {
    expect(deriveAlerts(inputs({ commands: [command] }), T0 + 5)).toEqual([
      expect.objectContaining({ key: `command:${command.id}`, source: "command", severity, title, evidence, since: T0, latched: true }),
    ]);
  });

  it.each([
    ["no warnings", [], null],
    ["one warning", ["Exposure 45 s not reachable; applied 30 s"], "Capture warning"],
    ["two warnings", ["ISO refused", "Files left on the card"], "Capture warnings (2)"],
  ] as const)("%s", (_name, warnings, title) => {
    const derived = deriveAlerts(inputs({ captures: [{ captureId: "cap-1", at: T0, warnings }] }), T0);
    if (title === null) {
      expect(derived).toEqual([]);
      return;
    }
    expect(derived).toEqual([expect.objectContaining({ key: "capture.warnings:cap-1", severity: "caution", title, evidence: warnings.join("; "), latched: true })]);
  });
});

describe("deriveAlerts: clock skew", () => {
  it.each([
    [null, null],
    [1_000, null],
    [1_001, "1.0"],
    [-4_200, "4.2"],
  ] as const)("median offset %s ms", (offset, seconds) => {
    const derived = deriveAlerts(inputs({ clock: { medianOffsetMs: offset } }), T0);
    if (seconds === null) {
      expect(derived).toEqual([]);
      return;
    }
    expect(derived).toEqual([expect.objectContaining({
      key: "clock.skew", severity: "caution", title: "Clock skew", action: { id: "open-diagnostics", label: "Open Diagnostics" },
      evidence: `Frames are arriving, but their timestamps are ${seconds} s off this device's clock. Check time sync.`,
    })]);
  });
});

describe("activityInProgress (what makes a loss Critical)", () => {
  const camera = (status: NonNullable<EquipmentState["camera"]>["status"], exposing = false) =>
    ({ connected: true, camera: { connected: true, cooling: false, temperature: null, status, exposing } }) as EquipmentState;

  it.each([
    ["no status", undefined, null],
    ["an idle camera", camera("idle"), null],
    ["live view alone", camera("streaming"), null],
    ["an exposure", camera("exposing", true), "exposure"],
    ["a focuser move", { connected: true, focuser: { connected: true, moving: true, position: 10 } }, "motion"],
    ["a focuser whose motion is unknown", { connected: true, focuser: { connected: true, moving: null, position: 10 } }, null],
    ["a slew", { connected: true, busy: { slewing: true } }, "motion"],
    ["an autofocus run", { connected: true, busy: { autofocus: true } }, "run"],
  ] as Array<[string, EquipmentState | undefined, string | null]>)("%s", (_name, status, expected) => {
    expect(activityInProgress(status)).toBe(expected);
  });
});

describe("held and suppressed sources", () => {
  it("holds every source whose facts are unknown", () => {
    expect(heldSources(inputs())).toEqual(["device", "camera", "preview", "measurement", "clock"]);
    expect(heldSources(inputs({
      devices: [], camera: { activity: "idle", connectionId: null, lastError: null },
      preview: { liveViewOn: false, waitingSince: null, lastFreshFrameAt: null },
      measurements: { liveViewOn: false, reachable: false, waitingSince: null, lastObservationAt: null },
      clock: { medianOffsetMs: null },
    }))).toEqual([]);
  });

  it("explains quiet classes in the plan's words", () => {
    expect(suppressedClasses(inputs({
      suppression: { configured: { camera: true, mount: false, focuser: false, filter_wheel: false }, measurementsUnavailable: "not reachable over the relay" },
    }))).toEqual([
      { class: "mount", text: "Mount alerts: no mount configured" },
      { class: "focuser", text: "Focuser alerts: no focuser configured" },
      { class: "filter_wheel", text: "Filter wheel alerts: no filter wheel configured" },
      { class: "measurement", text: "Measurement alerts: not reachable over the relay" },
    ]);
  });
});

// ── Lifecycle ────────────────────────────────────────────────────────────

function raised(conditions: AlertCondition[], now = T0): AlertState {
  return syncAlerts(emptyAlertState(), conditions, now);
}

describe("lifecycle (plan 4.7: Active-unacknowledged → Active-acknowledged → Cleared-unacknowledged → Cleared)", () => {
  const a = cond("a", "serious");

  it("raises a new condition as Active-unacknowledged", () => {
    expect(raised([a]).entries.a).toMatchObject({ state: "active-unacknowledged", raisedAt: T0, since: T0, acknowledgedAt: null, clearedAt: null, latched: false });
  });

  it("Active-unacknowledged → Active-acknowledged on acknowledge", () => {
    expect(acknowledgeAlert(raised([a]), "a", T0 + 1).entries.a).toMatchObject({ state: "active-acknowledged", acknowledgedAt: T0 + 1 });
  });

  it("Active-unacknowledged → Cleared-unacknowledged when the condition clears", () => {
    expect(syncAlerts(raised([a]), [], T0 + 2).entries.a).toMatchObject({ state: "cleared-unacknowledged", clearedAt: T0 + 2 });
  });

  it("Cleared-unacknowledged → Cleared on acknowledge, then is pruned", () => {
    const cleared = acknowledgeAlert(syncAlerts(raised([a]), [], T0 + 2), "a", T0 + 3);
    expect(cleared.entries.a).toMatchObject({ state: "cleared", acknowledgedAt: T0 + 3 });
    expect(syncAlerts(cleared, [], T0 + 4).entries.a).toBeUndefined();
  });

  it("Active-acknowledged → Cleared when the condition clears", () => {
    const acked = acknowledgeAlert(raised([a]), "a", T0 + 1);
    expect(syncAlerts(acked, [], T0 + 2).entries.a).toMatchObject({ state: "cleared", clearedAt: T0 + 2 });
  });

  it("a condition that returns while Cleared-unacknowledged is a new occurrence", () => {
    const returned = syncAlerts(syncAlerts(raised([a]), [], T0 + 2), [{ ...a, since: T0 + 3 }], T0 + 3);
    expect(returned.entries.a).toMatchObject({ state: "active-unacknowledged", raisedAt: T0 + 3, since: T0 + 3, clearedAt: null });
    expect(returned.raises).toHaveLength(2);
  });

  it("a condition that returns after Cleared is raised again", () => {
    const acked = acknowledgeAlert(raised([a]), "a", T0 + 1);
    const cleared = syncAlerts(acked, [], T0 + 2);
    expect(syncAlerts(cleared, [a], T0 + 3).entries.a).toMatchObject({ state: "active-unacknowledged", raisedAt: T0 + 3, acknowledgedAt: null });
  });

  it("escalation asks for acknowledgement again", () => {
    const acked = acknowledgeAlert(raised([cond("link.lost", "serious", { source: "link" })]), "link.lost", T0 + 1);
    const escalated = syncAlerts(acked, [cond("link.lost", "critical", { source: "link", title: "Link lost during exposure" })], T0 + 2);
    expect(escalated.entries["link.lost"]).toMatchObject({ state: "active-unacknowledged", severity: "critical", title: "Link lost during exposure", acknowledgedAt: null, raisedAt: T0 });
  });

  it("a held source keeps its alerts while its facts are unknown", () => {
    const camera = cond("camera.error", "serious", { source: "camera" });
    const held = syncAlerts(raised([camera]), [], T0 + 5, ["camera"]);
    expect(held.entries["camera.error"]).toMatchObject({ state: "active-unacknowledged" });
    expect(syncAlerts(held, [], T0 + 6).entries["camera.error"]).toMatchObject({ state: "cleared-unacknowledged" });
  });

  it.each(["active-acknowledged", "cleared"] as const)("acknowledging an alert already %s changes nothing", (target) => {
    let state = acknowledgeAlert(raised([a]), "a", T0 + 1);
    if (target === "cleared") state = syncAlerts(state, [], T0 + 2);
    expect(acknowledgeAlert(state, "a", T0 + 9)).toBe(state);
    expect(acknowledgeAlert(state, "missing", T0 + 9)).toBe(state);
  });

  it("acknowledges everything at once", () => {
    const state = acknowledgeAll(syncAlerts(raised([a, cond("b")]), [cond("b")], T0 + 1), T0 + 2);
    expect(state.entries.a.state).toBe("cleared");
    expect(state.entries.b.state).toBe("active-acknowledged");
  });

  describe("latched events", () => {
    const rejected = cond("command:c1", "serious", { source: "command", latched: true });

    it("stay Active-unacknowledged when no longer derived", () => {
      expect(syncAlerts(raised([rejected]), [], T0 + 60_000).entries["command:c1"].state).toBe("active-unacknowledged");
    });

    it("go to Cleared on acknowledge and are never raised twice while still derived", () => {
      const acked = acknowledgeAlert(raised([rejected]), "command:c1", T0 + 1);
      expect(acked.entries["command:c1"]).toMatchObject({ state: "cleared", acknowledgedAt: T0 + 1, clearedAt: T0 + 1 });
      const again = syncAlerts(acked, [rejected], T0 + 2);
      expect(again.entries["command:c1"].state).toBe("cleared");
      expect(again.raises).toHaveLength(1);
      expect(syncAlerts(again, [], T0 + 3).entries["command:c1"]).toBeUndefined();
    });
  });
});

describe("dedupe across repeated derivations", () => {
  it("one alert, one raise and the first `since` for a condition derived every second", () => {
    let state = emptyAlertState();
    for (let second = 11; second <= 70; second++) {
      const now = T0 + second * 1000;
      const feed = inputs({ link: { ...liveLink, lastFreshAt: now }, preview: { liveViewOn: true, waitingSince: T0, lastFreshFrameAt: null } });
      state = syncAlerts(state, deriveAlerts(feed, now), now);
    }
    expect(Object.keys(state.entries)).toEqual(["preview.no-frames"]);
    expect(state.raises).toHaveLength(1);
    expect(state.entries["preview.no-frames"]).toMatchObject({ since: T0 + 10_000, raisedAt: T0 + 11_000 });
  });

  it("keeps the entry's identity when nothing changed", () => {
    const first = raised([cond("a")]);
    expect(syncAlerts(first, [cond("a")], T0 + 1).entries.a).toBe(first.entries.a);
  });

  it("updates evidence in place without a new raise", () => {
    const next = syncAlerts(raised([cond("clock.skew")]), [cond("clock.skew", "caution", { evidence: "4.3 s off", since: T0 + 9 })], T0 + 9);
    expect(next.entries["clock.skew"]).toMatchObject({ evidence: "4.3 s off", since: T0, raisedAt: T0 });
    expect(next.raises).toHaveLength(1);
  });

  it("collapses a key repeated within one derivation", () => {
    const state = raised([cond("a", "serious"), cond("a", "caution")]);
    expect(Object.keys(state.entries)).toEqual(["a"]);
    expect(state.entries.a.severity).toBe("serious");
    expect(state.raises).toHaveLength(1);
  });
});

// ── Shelving ─────────────────────────────────────────────────────────────

describe("shelving (anything below Critical; 15 min, 1 h or the session)", () => {
  const a = cond("a", "serious");

  it.each([
    ["15m", 15 * MIN],
    ["1h", 60 * MIN],
  ] as const)("a %s shelf leaves the banner, stays listed with its expiry and returns when it expires", (duration, ms) => {
    expect(SHELF_DURATIONS[duration]).toBe(ms);
    const shelved = shelveAlert(raised([a]), "a", duration, T0 + 1);
    expect(selectBanner(shelved, T0 + 1)).toBeNull();
    expect(selectAlertList(shelved, T0 + 1)).toEqual([expect.objectContaining({ key: "a", shelf: { shelvedAt: T0 + 1, until: T0 + 1 + ms } })]);
    expect(selectBanner(shelved, T0 + ms)).toBeNull();
    expect(selectBanner(shelved, T0 + 1 + ms)).toMatchObject({ kind: "alert", alert: { key: "a" } });
    expect(expireShelves(shelved, T0 + 1 + ms).shelves).toEqual({});
  });

  it("a session shelf never expires", () => {
    const shelved = shelveAlert(raised([a]), "a", "session", T0);
    expect(shelfOf(shelved, "a", T0 + 24 * 60 * MIN)).toEqual({ shelvedAt: T0, until: null });
    expect(expireShelves(shelved, T0 + 24 * 60 * MIN)).toBe(shelved);
  });

  it("Critical cannot be shelved", () => {
    const critical = raised([cond("link.lost", "critical", { source: "link" })]);
    expect(canShelve(critical.entries["link.lost"])).toBe(false);
    expect(shelveAlert(critical, "link.lost", "15m", T0)).toBe(critical);
    expect(selectBanner(critical, T0)).toMatchObject({ kind: "alert", alert: { key: "link.lost" } });
  });

  it("an alert that escalates to Critical loses its shelf", () => {
    const shelved = shelveAlert(raised([a]), "a", "1h", T0);
    const escalated = syncAlerts(shelved, [cond("a", "critical")], T0 + 1);
    expect(escalated.shelves).toEqual({});
    expect(selectBanner(escalated, T0 + 1)).toMatchObject({ kind: "alert", alert: { key: "a", severity: "critical" } });
  });

  it("an acknowledged alert still active comes back unacknowledged when its shelf expires", () => {
    const shelved = shelveAlert(acknowledgeAlert(raised([a]), "a", T0 + 1), "a", "15m", T0 + 1);
    const expired = syncAlerts(shelved, [a], T0 + 1 + 15 * MIN);
    expect(expired.entries.a.state).toBe("active-unacknowledged");
    expect(selectBanner(expired, T0 + 1 + 15 * MIN)).toMatchObject({ kind: "alert", alert: { key: "a" } });
  });

  it("the shelf holds across a clear and a re-raise of the same key", () => {
    const shelved = shelveAlert(raised([a]), "a", "1h", T0);
    const back = syncAlerts(syncAlerts(acknowledgeAlert(syncAlerts(shelved, [], T0 + 1), "a", T0 + 2), [], T0 + 3), [a], T0 + 4);
    expect(back.entries.a.state).toBe("active-unacknowledged");
    expect(selectBanner(back, T0 + 4)).toBeNull();
  });

  it("unshelving returns it at once", () => {
    const shelved = shelveAlert(raised([a]), "a", "session", T0);
    expect(selectBanner(unshelveAlert(shelved, "a"), T0)).toMatchObject({ kind: "alert", alert: { key: "a" } });
    expect(unshelveAlert(raised([a]), "a").shelves).toEqual({});
  });

  it("ignores an unknown key", () => {
    const state = raised([a]);
    expect(shelveAlert(state, "missing", "15m", T0)).toBe(state);
  });
});

// ── Banner and list ──────────────────────────────────────────────────────

describe("banner: one at a time, most severe then newest", () => {
  it("prefers severity over age", () => {
    const state = syncAlerts(raised([cond("old-serious", "serious")]), [cond("old-serious", "serious"), cond("new-caution", "caution")], T0 + 5);
    expect(selectBanner(state, T0 + 5)).toMatchObject({ kind: "alert", alert: { key: "old-serious" } });
  });

  it("prefers the newest among equals", () => {
    const state = syncAlerts(raised([cond("first")]), [cond("first"), cond("second")], T0 + 5);
    expect(bannerCandidates(state, T0 + 5).map((entry) => entry.key)).toEqual(["second", "first"]);
  });

  it("skips acknowledged alerts and keeps cleared-unacknowledged ones", () => {
    let state = raised([cond("acked", "critical", { source: "link" }), cond("gone", "caution")]);
    state = acknowledgeAlert(state, "acked", T0 + 1);
    state = syncAlerts(state, [cond("acked", "critical", { source: "link" })], T0 + 2);
    expect(selectBanner(state, T0 + 2)).toMatchObject({ kind: "alert", alert: { key: "gone", state: "cleared-unacknowledged" } });
    expect(unacknowledgedCount(state, T0 + 2)).toBe(1);
  });

  it("shows nothing when everything is acknowledged", () => {
    expect(selectBanner(acknowledgeAll(raised([cond("a")]), T0), T0)).toBeNull();
  });

  it("lists everything not yet Cleared in banner order", () => {
    let state = raised([cond("caution"), cond("serious", "serious")]);
    state = acknowledgeAlert(state, "serious", T0 + 1);
    expect(selectAlertList(state, T0 + 1).map((item) => [item.key, item.state])).toEqual([
      ["serious", "active-acknowledged"],
      ["caution", "active-unacknowledged"],
    ]);
  });
});

describe("flood: more than 10 alerts in 10 minutes collapse into one summary", () => {
  function raiseMany(count: number, start = T0, step = 1_000): AlertState {
    let state = emptyAlertState();
    const live: AlertCondition[] = [];
    for (let i = 0; i < count; i++) {
      live.push(cond(`k${i}`, i === 3 ? "serious" : "caution"));
      state = syncAlerts(state, live, start + i * step);
    }
    return state;
  }

  it("10 alerts are not a flood", () => {
    const state = raiseMany(FLOOD_THRESHOLD);
    expect(selectFlood(state, T0 + 10_000)).toBeNull();
    expect(selectBanner(state, T0 + 10_000)).toMatchObject({ kind: "alert", alert: { key: "k3" } });
  });

  it("11 alerts are a flood, summarised with the most severe", () => {
    const banner = selectBanner(raiseMany(FLOOD_THRESHOLD + 1), T0 + 11_000);
    expect(banner).toEqual({
      kind: "flood",
      flood: expect.objectContaining({ count: 11, windowMs: FLOOD_WINDOW_MS, severity: "serious", title: "Alert flood: 11 alerts in 10 min", evidence: "Most severe: Title k3" }),
    });
  });

  it("counts only raises inside the window: one exactly 10 min old has left it", () => {
    const state = raiseMany(FLOOD_THRESHOLD + 1);
    expect(selectFlood(state, T0 + FLOOD_WINDOW_MS - 1)).not.toBeNull();
    expect(selectFlood(state, T0 + FLOOD_WINDOW_MS)).toBeNull();
  });

  it("counts a chattering condition's every raise", () => {
    let state = emptyAlertState();
    for (let i = 0; i <= FLOOD_THRESHOLD; i++) {
      state = syncAlerts(state, [cond("chatter")], T0 + i * 2_000);
      state = syncAlerts(state, [], T0 + i * 2_000 + 1_000);
    }
    expect(selectFlood(state, T0 + 30_000)).toMatchObject({ count: 11 });
  });

  it("excludes shelved alerts from the count", () => {
    const state = shelveAlert(raiseMany(FLOOD_THRESHOLD + 1), "k0", "15m", T0 + 11_000);
    expect(selectFlood(state, T0 + 11_000)).toBeNull();
  });

  it("ends when nothing is left to acknowledge", () => {
    expect(selectBanner(acknowledgeAll(raiseMany(FLOOD_THRESHOLD + 1), T0 + 11_000), T0 + 11_000)).toBeNull();
  });

  it("prunes raises older than the window", () => {
    const state = syncAlerts(raiseMany(FLOOD_THRESHOLD + 1), [], T0 + FLOOD_WINDOW_MS + 20_000);
    expect(state.raises).toEqual([]);
  });
});

describe("assertive announcements (plan 4.7 ARIA)", () => {
  it("announces new Serious and Critical alerts once, and escalations", () => {
    const before = emptyAlertState();
    const after = raised([cond("s", "serious"), cond("c", "caution"), cond("x", "critical", { source: "link" })]);
    expect(newAssertiveAlerts(before, after, T0).map((entry) => entry.key)).toEqual(["x", "s"]);
    const again = syncAlerts(after, [cond("s", "serious"), cond("c", "caution"), cond("x", "critical", { source: "link" })], T0 + 1);
    expect(newAssertiveAlerts(after, again, T0 + 1)).toEqual([]);
    const escalated = syncAlerts(again, [cond("s", "serious"), cond("c", "serious"), cond("x", "critical", { source: "link" })], T0 + 2);
    expect(newAssertiveAlerts(again, escalated, T0 + 2).map((entry) => entry.key)).toEqual(["c"]);
  });

  it("stays quiet for a shelved alert and speaks when it returns", () => {
    const shelved = shelveAlert(raised([cond("s", "serious")]), "s", "15m", T0);
    const back = expireShelves(shelved, T0 + 15 * MIN);
    expect(newAssertiveAlerts(emptyAlertState(), shelved, T0)).toEqual([]);
    expect(newAssertiveAlerts(shelved, back, T0 + 15 * MIN).map((entry) => entry.key)).toEqual(["s"]);
  });
});

// ── Store ────────────────────────────────────────────────────────────────

describe("alert store with an injected clock", () => {
  it("derives, acknowledges, shelves and expires on the injected clock", () => {
    let now = T0;
    const store = createAlertStore(() => now);
    const lost: AlertInputs = { link: liveLink, camera: { activity: "error", connectionId: "conn-1", lastError: "PTP timeout" }, suppression: { configured: { mount: false } } };

    now = T0 + 5_000;
    store.getState().update(lost);
    expect(Object.keys(store.getState().entries).sort()).toEqual(["camera.reconnect-required:conn-1", "link.lost"]);
    expect(store.getState().suppressed).toEqual([{ class: "mount", text: "Mount alerts: no mount configured" }]);
    const suppressed = store.getState().suppressed;

    // Link lost is Serious here, so it can be shelved; the store's clock dates the shelf.
    store.getState().shelve("link.lost", "15m");
    expect(store.getState().shelves["link.lost"]).toEqual({ shelvedAt: T0 + 5_000, until: T0 + 5_000 + 15 * MIN });

    now = T0 + 6_000;
    store.getState().update(lost);
    expect(store.getState().suppressed).toBe(suppressed);
    store.getState().acknowledge("camera.reconnect-required:conn-1");
    expect(store.getState().entries["camera.reconnect-required:conn-1"]).toMatchObject({ state: "active-acknowledged", acknowledgedAt: T0 + 6_000 });

    now = T0 + 5_000 + 15 * MIN;
    store.getState().tick();
    expect(store.getState().shelves).toEqual({});

    store.getState().unshelve("link.lost");
    store.getState().acknowledgeAll();
    store.getState().sync([]);
    expect(store.getState().entries["link.lost"]).toMatchObject({ state: "cleared" });
  });
});
