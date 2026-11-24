import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { CamParam } from "../../api/achernar";
import type { EquipmentState, RelayCommandResult } from "../../types/achernar";
import { createCommandStore, type CommandRecord } from "./lifecycle";
import { actionRegistry } from "./registry";
import { createRunner, NotSentError, type RunnerDeps } from "./runner";
import { LATE_WINDOW_MS, type StatusSnapshot } from "./verify";

function camera(patch: Partial<NonNullable<EquipmentState["camera"]>> = {}): EquipmentState {
  return {
    camera: { connected: true, connection_id: "c1", cooling: false, temperature: null, status: "idle", streaming: false, ...patch },
  } as EquipmentState;
}

function harness(overrides: Partial<RunnerDeps> = {}) {
  let snapshot: StatusSnapshot | null = { state: camera(), fresh: true, receivedAt: Date.now() };
  const listeners = new Set<() => void>();
  const store = createCommandStore({ now: () => Date.now() });
  const sent: Array<{ action: string; payload: Record<string, unknown> }> = [];
  const reconnects: Array<string | null> = [];
  const deps: RunnerDeps = {
    store,
    registry: actionRegistry,
    transport: () => "direct",
    send: async (action, payload) => {
      sent.push({ action, payload });
      return { ok: true, payload: {} };
    },
    sendDirect: async () => ({}),
    status: () => snapshot,
    subscribeStatus: (listener) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    refetch: () => {},
    now: () => Date.now(),
    onReconnectRequired: (id) => { reconnects.push(id); },
    ...overrides,
  };
  const runner = createRunner(deps);
  const publish = (state: EquipmentState, fresh = true) => {
    snapshot = { state, fresh, receivedAt: Date.now() };
    for (const l of [...listeners]) l();
  };
  return { runner, store, sent, reconnects, publish, listeners };
}

async function settle(done: Promise<CommandRecord>, ms = 0): Promise<CommandRecord> {
  await vi.advanceTimersByTimeAsync(ms);
  return done;
}

beforeEach(() => {
  vi.useFakeTimers();
  vi.setSystemTime(new Date("2026-11-23T21:00:00Z"));
});
afterEach(() => vi.useRealTimers());

describe("runAction", () => {
  it("verifies start live view once fresh status shows streaming", async () => {
    const h = harness();
    const handle = h.runner.run("camera.start_stream", { payload: { format_index: 2 } });
    if (!handle.ok) throw new Error("not begun");
    expect(h.store.getState().records[handle.id].state).toBe("requested");
    await vi.advanceTimersByTimeAsync(0);
    expect(h.sent).toEqual([{ action: "camera.start_stream", payload: { format_index: 2 } }]);
    expect(h.store.getState().records[handle.id].state).toBe("accepted");
    h.publish(camera({ streaming: true, status: "streaming" }));
    const record = await settle(handle.done);
    expect(record.state).toBe("verified");
    expect(record.verdict?.label).toBe("Live view on");
  });

  it("never verifies from stale status, and times out on the verifier's window", async () => {
    const h = harness();
    h.publish(camera({ streaming: true, status: "streaming" }));
    const handle = h.runner.run("camera.stop_stream");
    if (!handle.ok) throw new Error("not begun");
    await vi.advanceTimersByTimeAsync(0);
    h.publish(camera({ streaming: false }), false);
    await vi.advanceTimersByTimeAsync(1000);
    expect(h.store.getState().records[handle.id].state).toBe("accepted");
    const record = await settle(handle.done, 5000);
    expect(record.state).toBe("verify-timeout");
  });

  it("blocks a duplicate while the first is in flight", async () => {
    const h = harness();
    const first = h.runner.run("camera.start_stream", { payload: { format_index: 0 } });
    const second = h.runner.run("camera.start_stream", { payload: { format_index: 0 } });
    expect(first.ok).toBe(true);
    expect(second).toMatchObject({ ok: false, reason: "duplicate" });
  });

  it("classifies a relay refusal without changing its words", async () => {
    const h = harness({
      transport: () => "relay",
      send: async () => ({ ok: false, error: "camera_busy: the camera is exposing" }) as RelayCommandResult,
    });
    const handle = h.runner.run("camera.capture", { payload: { exposure: 2 } });
    if (!handle.ok) throw new Error("not begun");
    const record = await settle(handle.done);
    expect(record.state).toBe("rejected");
    expect(record.error?.code).toBe("camera_busy");
  });

  it("treats a NotSentError as Not sent, and any other throw as possibly sent", async () => {
    const h = harness();
    const a = h.runner.run("camera.capture", { send: async () => { throw new NotSentError("No camera connected."); } });
    const b = h.runner.run("camera.set_parameter", { payload: { name: "iso", value: 3 }, send: async () => { throw new TypeError("Failed to fetch"); } });
    if (!a.ok || !b.ok) throw new Error("not begun");
    expect((await settle(a.done)).state).toBe("not-sent");
    expect((await settle(b.done)).state).toBe("indeterminate");
  });

  it("reports capture progress from status while the request is open", async () => {
    let resolve!: (value: RelayCommandResult) => void;
    const h = harness({ send: () => new Promise((r) => { resolve = r; }) });
    const handle = h.runner.run("camera.capture", { payload: { exposure: 120 } });
    if (!handle.ok) throw new Error("not begun");
    h.publish(camera({ status: "exposing", exposing: true, progress: 0.35 }));
    expect(h.store.getState().records[handle.id].state).toBe("requested");
    expect(h.store.getState().records[handle.id].progress?.label).toBe("Exposing · est. 42 of 120\u202fs");
    resolve({ ok: true, payload: { status: "committed", assets: [] } });
    const record = await settle(handle.done);
    expect(record.state).toBe("not-verifiable");
  });

  it("verifies a control write from the re-read, within ±step/2", async () => {
    const iso: CamParam = { name: "exposure", kind: "number", read_only: false, min: 0, max: 100, step: 0.5, default: 1, current: 1, choices: [] };
    const h = harness({ send: async () => ({ ok: true, payload: { status: "ok", name: "exposure" } }) });
    const handle = h.runner.run("camera.set_parameter", {
      payload: { name: "exposure", value: 10 },
      control: iso,
      readParameters: async () => [{ ...iso, current: 10.2 }],
    });
    if (!handle.ok) throw new Error("not begun");
    const record = await settle(handle.done, 10);
    expect(record.state).toBe("verified");
    expect(record.verdict?.label).toBe("Applied 10.2");
  });

  it("shows a different applied value as Applied differently", async () => {
    const shutter: CamParam = { name: "shutterspeed", kind: "selection", read_only: false, min: 0, max: 2, step: 1, default: 0, current: 0, choices: ["1/100", "1/50", "1/25"] };
    const h = harness();
    const handle = h.runner.run("camera.set_parameter", {
      payload: { name: "shutterspeed", value: 2 },
      control: shutter,
      readParameters: async () => [{ ...shutter, current: 1 }],
    });
    if (!handle.ok) throw new Error("not begun");
    const record = await settle(handle.done, 10);
    expect(record.state).toBe("applied-differently");
    expect(record.verdict?.label).toBe("Applied 1/50 (asked 1/25)");
  });

  it("watches an Indeterminate start for 120 s and marks it Verified · late", async () => {
    const h = harness({
      transport: () => "relay",
      send: async () => ({ ok: null, pending: true }) as RelayCommandResult,
    });
    const handle = h.runner.run("camera.start_stream", { payload: { format_index: 0 } });
    if (!handle.ok) throw new Error("not begun");
    await vi.advanceTimersByTimeAsync(0);
    expect(h.store.getState().records[handle.id].state).toBe("indeterminate");
    await vi.advanceTimersByTimeAsync(30_000);
    h.publish(camera({ streaming: true, status: "streaming" }));
    const record = await settle(handle.done);
    expect(record.state).toBe("verified-late");
  });

  it("ends the late watch after the window without a verdict", async () => {
    const h = harness({ transport: () => "relay", send: async () => ({ ok: null, pending: true }) as RelayCommandResult });
    h.publish(camera({ streaming: true, status: "streaming" }));
    const handle = h.runner.run("camera.stop_stream");
    if (!handle.ok) throw new Error("not begun");
    const record = await settle(handle.done, LATE_WINDOW_MS + 1000);
    expect(record.state).toBe("indeterminate");
    expect(record.watchUntil).toBeNull();
    expect(h.listeners.size).toBe(0);
  });

  it("asks for confirmation before resending after Indeterminate", async () => {
    const h = harness({ transport: () => "relay", send: async () => ({ ok: null, pending: true }) as RelayCommandResult });
    const first = h.runner.run("focuser.move_relative", { payload: { steps: 100 } });
    if (!first.ok) throw new Error("not begun");
    await settle(first.done);
    expect(h.runner.run("focuser.move_relative", { payload: { steps: 100 } })).toMatchObject({ ok: false, reason: "confirm-after-indeterminate" });
    expect(h.runner.run("focuser.move_relative", { payload: { steps: 100 }, confirmed: true }).ok).toBe(true);
  });

  it("remembers a 409 camera_reconnect_required against the camera's connection", async () => {
    const h = harness({
      send: async () => { throw Object.assign(new Error("HTTP 409"), { status: 409, bodyText: JSON.stringify({ error: { code: "camera_reconnect_required", message: "reconnect" } }) }); },
    });
    const handle = h.runner.run("camera.start_stream", { payload: { format_index: 0 } });
    if (!handle.ok) throw new Error("not begun");
    const record = await settle(handle.done);
    expect(record.state).toBe("rejected");
    expect(h.reconnects).toEqual(["c1"]);
  });

  it("sends autofocus over the daemon's HTTP route, never the relay", async () => {
    const direct = vi.fn(async () => ({}));
    const h = harness({ transport: () => "relay", sendDirect: direct });
    const handle = h.runner.run("focus.abort");
    if (!handle.ok) throw new Error("not begun");
    const record = await settle(handle.done);
    expect(direct).toHaveBeenCalledOnce();
    expect(h.sent).toEqual([]);
    expect(record.state).toBe("not-verifiable");
  });
});

describe("stopMotion", () => {
  it("sends each named abort in parallel and aborts motion records in flight", async () => {
    const h = harness({ send: (action, payload) => {
      h.sent.push({ action, payload });
      return action === "focuser.move_absolute" ? new Promise(() => {}) : Promise.resolve({ ok: true, payload: {} });
    } });
    const move = h.runner.run("focuser.move_absolute", { payload: { position: 1000 } });
    if (!move.ok) throw new Error("not begun");
    const stops = h.runner.stopMotion({ mount: true, focuser: true, autofocus: false });
    expect(stops.map((s) => s.action)).toEqual(["mount.abort", "focuser.abort"]);
    expect(stops.every((s) => s.handle.ok)).toBe(true);
    expect(h.store.getState().records[move.id].state).toBe("aborted");
    await vi.advanceTimersByTimeAsync(0);
    expect(h.sent.map((s) => s.action)).toEqual(["focuser.move_absolute", "mount.abort", "focuser.abort"]);
  });

  it("is never duplicate-blocked", () => {
    const h = harness({ send: () => new Promise(() => {}) });
    h.runner.stopMotion({ mount: true, focuser: false, autofocus: false });
    const again = h.runner.stopMotion({ mount: true, focuser: false, autofocus: false });
    expect(again[0].handle.ok).toBe(true);
  });
});
