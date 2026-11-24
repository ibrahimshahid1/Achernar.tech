import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { createCommandStore } from "@/lib/commands/lifecycle";
import { REASONS } from "@/lib/capabilities";
import { useStatusStore } from "@/lib/telemetry/statusStore";
import type { EquipmentState } from "@/types/achernar";

const stopMotion = vi.fn();
vi.mock("@/lib/commands/runner", () => ({
  stopMotion: (...args: unknown[]) => stopMotion(...args),
}));

const { decideStop, latchFrom, localClock, sendStopMotion, stopBanner, stopWord, useStopLatch } = await import("./stop");
const { useAnnouncer } = await import("./shellUi");

const MOUNT: EquipmentState = {
  connected: true,
  mount: { connected: true, tracking: true, ra: 1, dec: 2, slewing: true },
  focuser: null,
};

describe("decideStop (plan 5.4 item 12, D19)", () => {
  it("is disabled only with no motion device in the last known status", () => {
    expect(decideStop(undefined, "relay")).toMatchObject({ enabled: false, reason: REASONS.noMotionDevices });
    expect(decideStop({ connected: true, mount: { connected: false, tracking: null, ra: null, dec: null }, focuser: null }, "relay"))
      .toMatchObject({ enabled: false, reason: "No motion devices connected" });
  });

  it("targets the connected devices, and autofocus only over direct HTTP", () => {
    expect(decideStop(MOUNT, "relay")).toEqual({ mount: true, focuser: false, autofocus: false, enabled: true, reason: null });
    const both: EquipmentState = { ...MOUNT, focuser: { connected: true, moving: null, position: null } };
    expect(decideStop(both, "direct")).toEqual({ mount: true, focuser: true, autofocus: true, enabled: true, reason: null });
  });

  it("without a transport it says so", () => {
    expect(decideStop(MOUNT, null)).toMatchObject({ enabled: false, reason: REASONS.noTransport });
  });
});

describe("the Stop latch", () => {
  beforeEach(() => {
    stopMotion.mockReset();
    useStopLatch.setState({ latch: null });
    useAnnouncer.setState({ polite: null, assertive: null });
  });
  afterEach(() => {
    useStatusStore.setState({ data: undefined, lastGood: undefined, failed: false });
  });

  it("sends from the last known status even when it is stale or failing, and latches", () => {
    useStatusStore.setState({ data: undefined, lastGood: MOUNT, failed: true });
    stopMotion.mockReturnValue([{ action: "mount.abort", handle: { ok: true, id: "cmd-9", done: Promise.resolve() } }]);
    expect(sendStopMotion(Date.UTC(2026, 10, 23, 3, 42, 10))).toBe(true);
    expect(stopMotion).toHaveBeenCalledWith({ mount: true, focuser: false, autofocus: false });
    expect(useStopLatch.getState().latch).toEqual({
      sentAt: Date.UTC(2026, 10, 23, 3, 42, 10),
      entries: [{ target: "mount", action: "mount.abort", recordId: "cmd-9" }],
    });
  });

  it("with no motion device it sends nothing and announces why", () => {
    useStatusStore.setState({ data: undefined, lastGood: undefined });
    expect(sendStopMotion()).toBe(false);
    expect(stopMotion).not.toHaveBeenCalled();
    expect(useStopLatch.getState().latch).toBeNull();
    expect(useAnnouncer.getState().polite?.text).toBe("No motion devices connected");
  });

  it("the banner words follow the records' lifecycle and stay until acknowledged", () => {
    let t = Date.UTC(2026, 10, 23, 3, 42, 10);
    const store = createCommandStore({ now: () => t });
    const mount = store.getState().begin({ action: "mount.abort", target: "mount", abortClass: true });
    const focuser = store.getState().begin({ action: "focuser.abort", target: "focuser", abortClass: true });
    if (!mount.ok || !focuser.ok) throw new Error("begin");
    const sentAt = t;
    const latch = latchFrom([
      { action: "mount.abort", handle: { ok: true, id: mount.id, done: Promise.resolve(store.getState().records[mount.id]) } },
      { action: "focuser.abort", handle: { ok: true, id: focuser.id, done: Promise.resolve(store.getState().records[focuser.id]) } },
    ], sentAt);
    const clock = localClock(sentAt);

    expect(stopBanner(latch, store.getState().records).title)
      .toBe(`Stop sent ${clock} · mount: requested · focuser: requested. Motion resumes only on a new command.`);

    t += 200;
    store.getState().dispatch(mount.id, { type: "outcome", classification: { state: "accepted", payload: {} } });
    store.getState().dispatch(focuser.id, { type: "outcome", classification: { state: "accepted", payload: {} } });
    expect(stopBanner(latch, store.getState().records).title)
      .toBe(`Stop sent ${clock} · mount: accepted · focuser: accepted. Motion resumes only on a new command.`);

    store.getState().dispatch(mount.id, { type: "verdict", verdict: { kind: "not-verifiable", label: "Accepted · no readback" } });
    store.getState().dispatch(focuser.id, { type: "verdict", verdict: { kind: "verified", label: "Verified" } });
    const settled = stopBanner(latch, store.getState().records);
    expect(settled.title).toBe(`Stop sent ${clock} · mount: accepted · focuser: verified. Motion resumes only on a new command.`);
    expect(settled.level).toBe("normal");

    useStopLatch.getState().set(latch);
    useStopLatch.getState().acknowledge();
    expect(useStopLatch.getState().latch).toBeNull();
  });

  it("a refused abort is named in the banner and raises its level", () => {
    const store = createCommandStore();
    const mount = store.getState().begin({ action: "mount.abort", target: "mount", abortClass: true });
    if (!mount.ok) throw new Error("begin");
    store.getState().dispatch(mount.id, {
      type: "outcome",
      classification: { state: "rejected", error: { code: "not_connected", message: "mount not connected", plain: "Mount not connected", status: 412, transport: "relay" } },
    });
    const view = stopBanner(latchFrom([{ action: "mount.abort", handle: { ok: true, id: mount.id, done: Promise.resolve(store.getState().records[mount.id]) } }], 0), store.getState().records);
    expect(view.title).toContain("mount: rejected: not_connected");
    expect(view.level).toBe("serious");
    expect(view.detail).toContain("Mount not connected");
  });

  it("words for every terminal state", () => {
    expect(stopWord(undefined)).toBe("not sent");
    const store = createCommandStore();
    const begun = store.getState().begin({ action: "focus.abort", target: "focus", abortClass: true });
    if (!begun.ok) throw new Error("begin");
    store.getState().dispatch(begun.id, { type: "outcome", classification: { state: "indeterminate", reason: "network", error: { code: null, message: "Failed to fetch", plain: null, status: null, transport: "direct" } } });
    expect(stopWord(store.getState().records[begun.id])).toBe("no result (may have run)");
  });
});
