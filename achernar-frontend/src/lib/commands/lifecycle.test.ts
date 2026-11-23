import { describe, expect, it } from "vitest";
import type { Classification } from "./classify";
import {
  canApply,
  createCommandStore,
  RESEND_CONFIRM_WINDOW_MS,
  createRecord,
  describe as describeRecord,
  isTerminal,
  LIFECYCLE_STATES,
  levelOf,
  reduce,
  type CommandRecord,
  type LifecycleEvent,
  type LifecycleState,
} from "./lifecycle";
import { LATE_WINDOW_MS, type Progress, type Verdict } from "./verify";

const plain = (text: string) => text.replace(/[\u202F\u00A0]/g, " ");

const T0 = 10_000;

const ACCEPTED: Classification = { state: "accepted", payload: { status: "streaming" } };
const REJECTED: Classification = {
  state: "rejected",
  error: { code: "camera_busy", message: "Camera control is busy with another operation", plain: "Camera busy with another operation", status: 409, transport: "direct" },
};
const NOT_SENT: Classification = {
  state: "not-sent",
  reason: "no-daemon",
  error: { code: null, message: "No daemon is reachable, by relay or on localhost.", plain: null, status: 503, transport: "relay" },
};
const PENDING: Classification = {
  state: "indeterminate",
  reason: "relay-pending",
  error: { code: null, message: "The relay's wait ended before the daemon reported a result.", plain: null, status: 202, transport: "relay" },
};
const MOVING: Progress = { label: "Moving", fraction: null, estimate: false };

const verdicts: Record<string, Verdict> = {
  verified: { kind: "verified", label: "Live view on · receiving" },
  "applied-differently": { kind: "applied-differently", label: "Applied 30 s (asked 45 s)" },
  "not-verifiable": { kind: "not-verifiable", label: "Accepted · no readback" },
  "verify-timeout": { kind: "timeout", label: "Accepted, not confirmed after 3 s" },
};

function record(partial: { lateVerifiable?: boolean; abortClass?: boolean; subject?: string | null } = {}): CommandRecord {
  return createRecord({ id: "r1", action: "camera.start_stream", target: "camera", at: T0, ...partial });
}

/** Drives a record through events, asserting each one applies. */
function through(start: CommandRecord, ...events: LifecycleEvent[]): CommandRecord {
  return events.reduce((r, e) => {
    const next = reduce(r, e);
    expect(next, `${e.type} from ${r.state}`).not.toBe(r);
    return next;
  }, start);
}

const requested = (r = record()) => through(r, { type: "request", at: T0 });
const accepted = (r = record()) => through(requested(r), { type: "outcome", at: T0 + 200, classification: ACCEPTED });
const inProgress = (r = record()) => through(accepted(r), { type: "progress", at: T0 + 300, progress: MOVING });
const indeterminate = (r = record({ lateVerifiable: true })) => through(requested(r), { type: "outcome", at: T0 + 15_000, classification: PENDING });

describe("lifecycle: every legal transition", () => {
  it("idle → requested", () => {
    const r = requested();
    expect(r.state).toBe("requested");
    expect(r.requestedAt).toBe(T0);
  });

  it.each<[string, Classification, LifecycleState]>([
    ["accepted", ACCEPTED, "accepted"],
    ["rejected", REJECTED, "rejected"],
    ["not sent", NOT_SENT, "not-sent"],
    ["indeterminate", PENDING, "indeterminate"],
  ])("requested → %s", (_name, classification, state) => {
    const r = through(requested(), { type: "outcome", at: T0 + 500, classification });
    expect(r.state).toBe(state);
    expect(r.respondedAt).toBe(T0 + 500);
    if (state === "accepted") expect(r.result).toEqual({ status: "streaming" });
    else expect(r.error).toEqual(classification.state === "accepted" ? null : classification.error);
  });

  it("indeterminate opens the late window only for observable effects", () => {
    expect(indeterminate().watchUntil).toBe(T0 + 15_000 + LATE_WINDOW_MS);
    expect(indeterminate(record({ lateVerifiable: false })).watchUntil).toBeNull();
  });

  it("indeterminate → verified · late, within 120 s", () => {
    const r = through(indeterminate(), { type: "late-verified", at: T0 + 15_000 + LATE_WINDOW_MS });
    expect(r.state).toBe("verified-late");
    expect(r.watchUntil).toBeNull();
    expect(r.settledAt).toBe(T0 + 15_000 + LATE_WINDOW_MS);
  });

  it("indeterminate: watch-ended closes the late window and keeps the state", () => {
    const r = through(indeterminate(), { type: "watch-ended", at: T0 + 20_000 });
    expect(r.state).toBe("indeterminate");
    expect(r.watchUntil).toBeNull();
  });

  it("accepted → in progress, on a progress event or a pending verdict with progress", () => {
    expect(inProgress().state).toBe("in-progress");
    const viaVerdict = through(accepted(), { type: "verdict", at: T0 + 300, verdict: { kind: "pending", progress: MOVING } });
    expect(viaVerdict.state).toBe("in-progress");
    expect(viaVerdict.progress).toEqual(MOVING);
  });

  it("in progress → in progress keeps the latest progress", () => {
    const later: Progress = { label: "Exposing · est. 42 of 120 s", fraction: 0.35, estimate: true };
    const r = through(inProgress(), { type: "progress", at: T0 + 400, progress: later });
    expect(r.state).toBe("in-progress");
    expect(r.progress).toEqual(later);
  });

  it.each(Object.entries(verdicts))("accepted → %s", (state, verdict) => {
    const r = through(accepted(), { type: "verdict", at: T0 + 1_000, verdict });
    expect(r.state).toBe(state);
    expect(r.verdict).toEqual(verdict);
    expect(r.settledAt).toBe(T0 + 1_000);
  });

  it.each(Object.entries(verdicts))("in progress → %s", (state, verdict) => {
    const r = through(inProgress(), { type: "verdict", at: T0 + 1_000, verdict });
    expect(r.state).toBe(state);
    expect(r.progress).toBeNull();
  });

  it("requested + progress annotates without leaving Requested (a capture still in flight)", () => {
    const exposing: Progress = { label: "Exposing · est. 42 of 120 s", fraction: 0.35, estimate: true };
    const r = through(requested(), { type: "progress", at: T0 + 42_000, progress: exposing });
    expect(r.state).toBe("requested");
    expect(describeRecord(r).label).toBe("Exposing · est. 42 of 120 s");
    // The response then arrives as usual.
    expect(through(r, { type: "outcome", at: T0 + 125_000, classification: ACCEPTED }).state).toBe("accepted");
  });

  it.each<[string, () => CommandRecord]>([
    ["idle", () => record()],
    ["requested", () => requested()],
    ["accepted", () => accepted()],
    ["in progress", () => inProgress()],
  ])("%s → aborted (user Stop)", (_name, make) => {
    const r = through(make(), { type: "abort", at: T0 + 5_000 });
    expect(r.state).toBe("aborted");
    expect(r.settledAt).toBe(T0 + 5_000);
  });

  it("records the path it took", () => {
    const r = through(inProgress(), { type: "verdict", at: T0 + 2_000, verdict: verdicts.verified });
    expect(r.history.map((h) => h.state)).toEqual(["idle", "requested", "accepted", "in-progress", "verified"]);
  });
});

describe("lifecycle: illegal events are ignored (same object back)", () => {
  const terminal: Array<[LifecycleState, () => CommandRecord]> = [
    ["rejected", () => through(requested(), { type: "outcome", at: T0 + 1, classification: REJECTED })],
    ["not-sent", () => through(requested(), { type: "outcome", at: T0 + 1, classification: NOT_SENT })],
    ["indeterminate", () => indeterminate()],
    ["verified-late", () => through(indeterminate(), { type: "late-verified", at: T0 + 20_000 })],
    ["verified", () => through(accepted(), { type: "verdict", at: T0 + 1, verdict: verdicts.verified })],
    ["applied-differently", () => through(accepted(), { type: "verdict", at: T0 + 1, verdict: verdicts["applied-differently"] })],
    ["not-verifiable", () => through(accepted(), { type: "verdict", at: T0 + 1, verdict: verdicts["not-verifiable"] })],
    ["verify-timeout", () => through(accepted(), { type: "verdict", at: T0 + 1, verdict: verdicts["verify-timeout"] })],
    ["aborted", () => through(accepted(), { type: "abort", at: T0 + 1 })],
  ];

  it("covers every terminal state", () => {
    expect(terminal.map(([s]) => s).sort()).toEqual(LIFECYCLE_STATES.filter(isTerminal).slice().sort());
  });

  it.each(terminal)("%s ignores outcome, progress, verdict and abort", (_state, make) => {
    const r = make();
    for (const event of [
      { type: "request", at: T0 + 9 },
      { type: "outcome", at: T0 + 9, classification: ACCEPTED },
      { type: "progress", at: T0 + 9, progress: MOVING },
      { type: "verdict", at: T0 + 9, verdict: verdicts.verified },
      { type: "abort", at: T0 + 9 },
    ] as LifecycleEvent[]) {
      expect(reduce(r, event), `${event.type} on ${r.state}`).toBe(r);
    }
  });

  it.each<[string, () => CommandRecord, LifecycleEvent]>([
    ["a second request", () => requested(), { type: "request", at: T0 + 1 }],
    ["an outcome before the request", () => record(), { type: "outcome", at: T0 + 1, classification: ACCEPTED }],
    ["a second outcome (a reply after the first)", () => accepted(), { type: "outcome", at: T0 + 1, classification: REJECTED }],
    ["an outcome while in progress", () => inProgress(), { type: "outcome", at: T0 + 1, classification: ACCEPTED }],
    ["a verdict before acceptance", () => requested(), { type: "verdict", at: T0 + 1, verdict: verdicts.verified }],
    ["a verdict on idle", () => record(), { type: "verdict", at: T0 + 1, verdict: verdicts.verified }],
    ["a pending verdict without progress", () => accepted(), { type: "verdict", at: T0 + 1, verdict: { kind: "pending", progress: null } }],
    ["progress on idle", () => record(), { type: "progress", at: T0 + 1, progress: MOVING }],
    ["late verification after 120 s", () => indeterminate(), { type: "late-verified", at: T0 + 15_000 + LATE_WINDOW_MS + 1 }],
    ["late verification without an observable effect", () => indeterminate(record({ lateVerifiable: false })), { type: "late-verified", at: T0 + 16_000 }],
    ["late verification of an accepted command", () => accepted(), { type: "late-verified", at: T0 + 1 }],
    ["watch-ended twice", () => through(indeterminate(), { type: "watch-ended", at: T0 + 16_000 }), { type: "watch-ended", at: T0 + 17_000 }],
    ["watch-ended outside Indeterminate", () => accepted(), { type: "watch-ended", at: T0 + 1 }],
  ])("ignores %s", (_name, make, event) => {
    const r = make();
    expect(reduce(r, event)).toBe(r);
    expect(canApply(r, event)).toBe(false);
  });
});

describe("severity and words per state (plan 4.2, 4.5)", () => {
  const at = (r: CommandRecord, now?: number) => {
    const shown = describeRecord(r, { actionLabel: "Start live view", now });
    return { level: shown.level, label: plain(shown.label) };
  };

  it.each<[string, () => CommandRecord, { level: string; label: string }]>([
    ["idle", () => record(), { level: "off", label: "Not sent yet" }],
    ["requested", () => requested(), { level: "active", label: "Requested start live view…" }],
    ["requested, with the control's own subject", () => requested(record({ subject: "ISO 800" })), { level: "active", label: "Requested ISO 800…" }],
    ["accepted", () => accepted(), { level: "active", label: "Accepted" }],
    ["in progress", () => inProgress(), { level: "active", label: "Moving" }],
    ["verified", () => through(accepted(), { type: "verdict", at: T0 + 1, verdict: verdicts.verified }), { level: "normal", label: "Live view on · receiving" }],
    ["verified · late", () => through(indeterminate(), { type: "late-verified", at: T0 + 20_000 }), { level: "normal", label: "Verified · late" }],
    ["applied differently", () => through(accepted(), { type: "verdict", at: T0 + 1, verdict: verdicts["applied-differently"] }), { level: "caution", label: "Applied 30 s (asked 45 s)" }],
    ["not verifiable", () => through(accepted(), { type: "verdict", at: T0 + 1, verdict: verdicts["not-verifiable"] }), { level: "standby", label: "Accepted · no readback" }],
    ["verify timeout", () => through(accepted(), { type: "verdict", at: T0 + 1, verdict: verdicts["verify-timeout"] }), { level: "caution", label: "Accepted, not confirmed after 3 s" }],
    ["rejected with a code", () => through(requested(), { type: "outcome", at: T0 + 1, classification: REJECTED }), { level: "serious", label: "Rejected: camera_busy" }],
    ["not sent, no daemon", () => through(requested(), { type: "outcome", at: T0 + 1, classification: NOT_SENT }), { level: "serious", label: "Not sent: No daemon is reachable, by relay or on localhost." }],
    ["aborted", () => through(accepted(), { type: "abort", at: T0 + 1 }), { level: "caution", label: "Aborted" }],
  ])("%s", (_name, make, expected) => {
    expect(at(make())).toEqual(expected);
  });

  it("indeterminate after a relay 202 says how long it waited and whether it still watches", () => {
    const r = indeterminate();
    expect(at(r, T0 + 20_000)).toEqual({ level: "caution", label: "No result within 15 s. The relay cannot report it later; watching device state." });
    expect(at(r, T0 + 15_000 + LATE_WINDOW_MS + 1).label).toBe("No result within 15 s. The relay cannot report it later; check the device state.");
    expect(at(indeterminate(record({ lateVerifiable: false })), T0 + 20_000).label).toBe("No result within 15 s. The relay cannot report it later; check the device state.");
  });

  it("indeterminate when Django's fallback lost the reply", () => {
    const lost: Classification = { state: "indeterminate", reason: "relay-lost-reply", error: { code: null, message: "Local daemon is not reachable from Django.", plain: null, status: 503, transport: "relay" } };
    const r = through(requested(record({ lateVerifiable: true })), { type: "outcome", at: T0 + 5_000, classification: lost });
    expect(at(r, T0 + 6_000).label).toBe("The relay lost the reply; the command may still be running. Watching device state.");
  });

  it("not sent because the action does not exist on this path is Unsupported, not Serious", () => {
    expect(levelOf({ state: "not-sent", notSent: "unsupported-action" })).toBe("unsupported");
    expect(levelOf({ state: "not-sent", notSent: "relay-disallowed" })).toBe("unsupported");
    expect(levelOf({ state: "not-sent", notSent: "validation" })).toBe("serious");
  });

  it("puts the plain-language line and the verbatim message under a rejected code", () => {
    const shown = describeRecord(through(requested(), { type: "outcome", at: T0 + 1, classification: REJECTED }));
    expect(shown.plain).toBe("Camera busy with another operation");
    expect(shown.detail).toBe("Camera control is busy with another operation");
  });
});

describe("command store", () => {
  function setup() {
    let now = T0;
    const store = createCommandStore({ now: () => now });
    return { store, s: () => store.getState(), tick: (ms: number) => (now += ms) };
  }

  it("begins a record in Requested at the injected clock", () => {
    const { s } = setup();
    const result = s().begin({ action: "camera.start_stream", target: "camera" });
    expect(result).toEqual({ ok: true, id: "cmd-1" });
    expect(s().records["cmd-1"]).toMatchObject({ state: "requested", requestedAt: T0 });
  });

  it("blocks a duplicate of the same action and target while one is in flight (rule 2)", () => {
    const { s } = setup();
    s().begin({ action: "camera.set_parameter", target: "camera:iso" });
    expect(s().begin({ action: "camera.set_parameter", target: "camera:iso" })).toEqual({ ok: false, reason: "duplicate", blockingId: "cmd-1" });
    expect(s().begin({ action: "camera.set_parameter", target: "camera:gain" }).ok).toBe(true);
    expect(s().begin({ action: "camera.capture", target: "camera" }).ok).toBe(true);
  });

  it("allows the retry once the first is terminal", () => {
    const { s } = setup();
    s().begin({ action: "camera.set_parameter", target: "camera:iso" });
    s().dispatch("cmd-1", { type: "outcome", classification: REJECTED });
    expect(s().begin({ action: "camera.set_parameter", target: "camera:iso" }).ok).toBe(true);
  });

  it("after Indeterminate, asks before the same request goes again, for 120 s", () => {
    const { s } = setup();
    s().begin({ action: "focuser.move_relative", target: "focuser", payload: { steps: 200 } });
    s().dispatch("cmd-1", { type: "outcome", classification: PENDING });
    expect(s().records["cmd-1"].state).toBe("indeterminate");
    // A relative move that may have run must not silently run twice.
    expect(s().begin({ action: "focuser.move_relative", target: "focuser" })).toEqual({ ok: false, reason: "confirm-after-indeterminate", blockingId: "cmd-1" });
    expect(s().begin({ action: "focuser.move_absolute", target: "focuser" }).ok).toBe(true);
    expect(s().begin({ action: "focuser.move_relative", target: "focuser", confirmed: true })).toEqual({ ok: true, id: "cmd-3" });
  });

  it("stops asking once the window passes, the record verifies late, or a newer request settled", () => {
    const { s, tick } = setup();
    s().begin({ action: "equipment.connect", target: "camera", lateVerifiable: true });
    s().dispatch("cmd-1", { type: "outcome", classification: PENDING });
    tick(RESEND_CONFIRM_WINDOW_MS);
    expect(s().recentIndeterminate("equipment.connect", "camera")?.id).toBe("cmd-1");
    tick(1);
    expect(s().recentIndeterminate("equipment.connect", "camera")).toBeNull();

    const late = setup();
    late.s().begin({ action: "equipment.connect", target: "camera", lateVerifiable: true });
    late.s().dispatch("cmd-1", { type: "outcome", classification: PENDING });
    late.s().dispatch("cmd-1", { type: "late-verified" });
    expect(late.s().begin({ action: "equipment.connect", target: "camera" }).ok).toBe(true);
    late.s().dispatch("cmd-2", { type: "outcome", classification: REJECTED });
    expect(late.s().recentIndeterminate("equipment.connect", "camera")).toBeNull();
  });

  it("never asks before an abort-class repeat", () => {
    const { s } = setup();
    s().begin({ action: "focuser.abort", target: "focuser", abortClass: true });
    s().dispatch("cmd-1", { type: "outcome", classification: PENDING });
    expect(s().begin({ action: "focuser.abort", target: "focuser", abortClass: true }).ok).toBe(true);
  });

  it("never blocks abort-class actions (rule 3)", () => {
    const { s } = setup();
    expect(s().begin({ action: "mount.abort", target: "mount", abortClass: true }).ok).toBe(true);
    expect(s().begin({ action: "mount.abort", target: "mount", abortClass: true }).ok).toBe(true);
  });

  it("logs every terminal state to the activity list (rule 7), with action, payload, timings, result and error", () => {
    const { s, tick } = setup();
    s().begin({ action: "camera.set_parameter", target: "camera:iso", payload: { name: "iso", value: 4 } });
    tick(300);
    s().dispatch("cmd-1", { type: "outcome", classification: REJECTED });
    expect(s().activity).toHaveLength(1);
    expect(s().activity[0]).toMatchObject({
      recordId: "cmd-1",
      action: "camera.set_parameter",
      payload: { name: "iso", value: 4 },
      state: "rejected",
      level: "serious",
      label: "Rejected: camera_busy",
      requestedAt: T0,
      respondedAt: T0 + 300,
      at: T0 + 300,
      error: REJECTED.state === "rejected" ? REJECTED.error : null,
    });
  });

  it("logs Indeterminate and then Verified · late as two entries", () => {
    const { s, tick } = setup();
    s().begin({ action: "camera.start_stream", target: "camera", lateVerifiable: true });
    tick(3_000);
    s().dispatch("cmd-1", { type: "outcome", classification: PENDING });
    tick(40_000);
    s().dispatch("cmd-1", { type: "late-verified" });
    expect(s().activity.map((a) => a.state)).toEqual(["indeterminate", "verified-late"]);
  });

  it("does not log non-terminal steps", () => {
    const { s } = setup();
    s().begin({ action: "focuser.move_absolute", target: "focuser" });
    s().dispatch("cmd-1", { type: "outcome", classification: ACCEPTED });
    s().dispatch("cmd-1", { type: "progress", progress: MOVING });
    expect(s().records["cmd-1"].state).toBe("in-progress");
    expect(s().activity).toHaveLength(0);
  });

  it("leaves the store untouched on an illegal event", () => {
    const { store, s } = setup();
    s().begin({ action: "camera.capture", target: "camera" });
    const before = store.getState();
    s().dispatch("cmd-1", { type: "verdict", verdict: verdicts.verified });
    s().dispatch("missing", { type: "abort" });
    expect(store.getState()).toBe(before);
  });

  it("Stop aborts every matching non-terminal record and spares abort-class ones", () => {
    const { s } = setup();
    s().begin({ action: "focuser.move_absolute", target: "focuser" });
    s().begin({ action: "mount.slew", target: "mount" });
    s().dispatch("cmd-2", { type: "outcome", classification: ACCEPTED });
    s().begin({ action: "mount.abort", target: "mount", abortClass: true });
    s().begin({ action: "camera.capture", target: "camera" });
    s().dispatch("cmd-4", { type: "outcome", classification: REJECTED });

    const aborted = s().abortActive((r) => r.target === "mount" || r.target === "focuser");
    expect(aborted).toEqual(["cmd-1", "cmd-2"]);
    expect(s().records["cmd-1"].state).toBe("aborted");
    expect(s().records["cmd-2"].state).toBe("aborted");
    expect(s().records["cmd-3"].state).toBe("requested");
    expect(s().activity.map((a) => [a.recordId, a.state])).toEqual([["cmd-4", "rejected"], ["cmd-1", "aborted"], ["cmd-2", "aborted"]]);
  });

  it("prunes old terminal records but never a watched Indeterminate one", () => {
    let now = T0;
    const store = createCommandStore({ now: () => now, maxRecords: 2 });
    const s = () => store.getState();
    s().begin({ action: "equipment.connect", target: "camera", lateVerifiable: true });
    s().dispatch("cmd-1", { type: "outcome", classification: PENDING });
    for (let i = 0; i < 3; i++) {
      now += 10;
      const begun = s().begin({ action: "camera.capture", target: "camera" });
      if (begun.ok) s().dispatch(begun.id, { type: "outcome", classification: REJECTED });
    }
    expect(Object.keys(s().records)).toContain("cmd-1");
    expect(s().order.length).toBe(2);
  });
});
