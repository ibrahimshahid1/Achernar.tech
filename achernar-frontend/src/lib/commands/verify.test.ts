import { describe, expect, it } from "vitest";
import type { CamParam } from "../../api/achernar";
import type { EquipmentState } from "../../types/achernar";
import {
  captureProgress,
  CONNECT_WINDOW_MS,
  FIRST_FRAME_GRACE_MS,
  LATE_WINDOW_MS,
  QUICK_WINDOW_MS,
  SETTLE_MS,
  verify,
  VERIFIERS,
  windowFor,
  type Verdict,
  type VerifierId,
  type VerifyContext,
} from "./verify";

/** Labels use the NIST thin space (U+202F) and mono NBSP; compare them as plain spaces. */
const plain = (text: string) => text.replace(/[\u202F\u00A0]/g, " ");
const summary = (v: Verdict) => (v.kind === "pending" ? { kind: v.kind, progress: v.progress?.label ?? null } : { kind: v.kind, label: plain(v.label) });

const T0 = 1_000_000;

function status(partial: Partial<EquipmentState>): EquipmentState {
  return { connected: true, ...partial };
}

function ctx(partial: Partial<VerifyContext> & { state?: EquipmentState; fresh?: boolean; receivedAt?: number; elapsed?: number }): VerifyContext {
  const { state, fresh = true, receivedAt, elapsed = 1_000, ...rest } = partial;
  return {
    action: "test",
    payload: {},
    response: {},
    baseline: null,
    status: state ? { state, fresh, receivedAt: receivedAt ?? T0 + elapsed } : null,
    since: T0,
    now: T0 + elapsed,
    ...rest,
  };
}

const run = (id: VerifierId, c: VerifyContext) => summary(verify(id, c));

const iso: CamParam = {
  name: "iso", label: "ISO", kind: "selection", read_only: false, min: 0, max: 20, step: 1, default: 0,
  current: 5, choices: ["Auto", "100", "200", "400", "800", "1600", "3200"],
};
const gain: CamParam = {
  name: "gain", label: "Gain", kind: "number", read_only: false, min: 0, max: 500, step: 10, default: 100,
  current: 100, choices: [],
};

describe("freshness: stale status never verifies", () => {
  it("ignores a stale snapshot that would otherwise match", () => {
    const c = ctx({ payload: { enabled: true }, state: status({ mount: { tracking: true, ra: 1, dec: 2 } }), fresh: false });
    expect(run("mount.set_tracking", c)).toEqual({ kind: "pending", progress: null });
  });

  it("times out a stale-only watch with the plan's words", () => {
    const c = ctx({ payload: { enabled: true }, state: status({ mount: { tracking: true, ra: 1, dec: 2 } }), fresh: false, elapsed: QUICK_WINDOW_MS });
    expect(run("mount.set_tracking", c)).toEqual({ kind: "timeout", label: "Accepted, not confirmed after 3 s" });
  });

  it("waits when there is no snapshot at all", () => {
    expect(run("camera.stream_stopped", ctx({}))).toEqual({ kind: "pending", progress: null });
  });
});

describe("camera.set_parameter", () => {
  it.each<[string, Partial<VerifyContext>, ReturnType<typeof summary>]>([
    ["selection, exact index on the re-read", { payload: { name: "iso", value: 4 }, parameters: [{ ...iso, current: 4 }] }, { kind: "verified", label: "Applied 800" }],
    ["selection, another index", { payload: { name: "iso", value: 4 }, parameters: [{ ...iso, current: 5 }] }, { kind: "applied-differently", label: "Applied 1600 (asked 800)" }],
    ["numeric within ±step/2", { payload: { name: "gain", value: 104 }, parameters: [{ ...gain, current: 100 }] }, { kind: "verified", label: "Applied 100" }],
    ["numeric at exactly step/2", { payload: { name: "gain", value: 105 }, parameters: [{ ...gain, current: 100 }] }, { kind: "verified", label: "Applied 100" }],
    ["numeric beyond step/2", { payload: { name: "gain", value: 106 }, parameters: [{ ...gain, current: 100 }] }, { kind: "applied-differently", label: "Applied 100 (asked 106)" }],
    ["bool is exact", { payload: { name: "cooler_on", value: 1 }, parameters: [{ ...gain, name: "cooler_on", kind: "bool", step: 1, current: 0 }] }, { kind: "applied-differently", label: "Applied off (asked on)" }],
    ["falls back to the response's read-back with the known control", { payload: { name: "iso", value: 4 }, response: { status: "ok", applied_value: 4 }, control: iso }, { kind: "verified", label: "Applied 800" }],
    ["prefers the re-read over the response", { payload: { name: "iso", value: 4 }, response: { applied_value: 4 }, parameters: [{ ...iso, current: 3 }] }, { kind: "applied-differently", label: "Applied 400 (asked 800)" }],
    ["waits for a read-back", { payload: { name: "iso", value: 4 }, response: null }, { kind: "pending", progress: null }],
    ["unit and decimals from the control", { payload: { name: "cooler_target", value: -10 }, parameters: [{ ...gain, name: "cooler_target", kind: "celsius", unit: "°C", step: 0.5, current: -9.5 }] }, { kind: "applied-differently", label: "Applied −9.5 °C (asked −10.0 °C)" }],
  ])("%s", (_name, partial, expected) => {
    expect(run("camera.set_parameter", ctx(partial))).toEqual(expected);
  });

  it("times out without a read-back after its window", () => {
    expect(run("camera.set_parameter", ctx({ payload: { name: "iso", value: 4 }, response: null, elapsed: 5_000 }))).toEqual({ kind: "timeout", label: "Accepted, not confirmed after 5 s" });
  });
});

describe("camera.start_stream: two stages", () => {
  const streaming = status({ camera: { cooling: false, temperature: null, streaming: true, status: "streaming" } });
  it.each<[string, Partial<VerifyContext> & { state?: EquipmentState; elapsed?: number }, ReturnType<typeof summary>]>([
    ["stage 0: not streaming yet", { state: status({ camera: { cooling: false, temperature: null, streaming: false } }) }, { kind: "pending", progress: null }],
    ["stage 1, frames not observable here", { state: streaming }, { kind: "verified", label: "Live view on" }],
    ["stage 1, waiting for the first frame", { state: streaming, freshFrame: false, elapsed: 1_000 }, { kind: "pending", progress: "Live view on · waiting for frames" }],
    ["stage 2: a fresh frame", { state: streaming, freshFrame: true }, { kind: "verified", label: "Live view on · receiving" }],
    ["stage 1 past the frame grace", { state: streaming, freshFrame: false, elapsed: FIRST_FRAME_GRACE_MS }, { kind: "verified", label: "Live view on · no fresh frame yet" }],
  ])("%s", (_name, partial, expected) => {
    expect(run("camera.start_stream", ctx(partial))).toEqual(expected);
  });
});

describe("camera.abort_exposure", () => {
  it("waits for release and allows download to continue", () => {
    const camera = { cooling: false, temperature: null, exposing: true };
    for (const open of [true, false]) {
      const c = ctx({ state: status({ camera: { ...camera, exposure_abortable: open } }) });
      expect(run("camera.abort_exposure", c).kind).toBe(open ? "pending" : "verified");
    }
  });
});

describe("camera.stop_stream and camera.abort", () => {
  it("verifies on streaming === false", () => {
    const c = ctx({ state: status({ camera: { cooling: false, temperature: null, streaming: false } }) });
    expect(run("camera.stream_stopped", c)).toEqual({ kind: "verified", label: "Live view off" });
  });
});

describe("camera.capture: the 0.25-stop threshold", () => {
  const committed = (metadata: Record<string, unknown>) => ({
    status: "committed",
    capture_id: "cap-1",
    id: "frame-1",
    assets: [{ role: "native_raw", media_type: "image/x-canon-cr3", relative_path: "a.cr3", byte_length: 10, sha256: "ab12" }],
    metadata,
  });
  it.each<[string, Record<string, unknown> | null, ReturnType<typeof summary>]>([
    ["0.033 s for 1/30: 0.014 stop, verified with the camera's label", committed({ exposure: 0.0333, requested_exposure: 1 / 30, exposure_error_stops: -0.0014, shutter: "1/30" }), { kind: "verified", label: "Applied 1/30 s" }],
    ["30 s for 45 s: −0.58 stop, applied differently", committed({ exposure: 30, requested_exposure: 45, exposure_error_stops: Math.log2(30 / 45), shutter: "30" }), { kind: "applied-differently", label: "Applied 30 s (asked 45 s)" }],
    // The daemon's own figure is trusted; `>= 0.25` is its warning threshold, so exactly 0.25 differs.
    ["exactly 0.25 stop is the daemon's warning threshold", committed({ exposure: 1.2, requested_exposure: 1, exposure_error_stops: 0.25 }), { kind: "applied-differently", label: "Applied 1.2 s (asked 1 s)" }],
    ["just under 0.25 stop", committed({ exposure: 1.18, requested_exposure: 1, exposure_error_stops: 0.2388 }), { kind: "verified", label: "Applied 1.18 s" }],
    ["no committed bundle", { status: "committed", assets: [], metadata: {} }, { kind: "not-verifiable", label: "Accepted · no readback" }],
    ["an asset without a checksum", { ...committed({ exposure: 1, requested_exposure: 1, exposure_error_stops: 0 }), assets: [{ role: "native_raw", sha256: "" }] }, { kind: "not-verifiable", label: "Accepted · no readback" }],
    ["delivered exposure missing (the daemon's 0.0 placeholder)", committed({ exposure: 0, requested_exposure: 1, exposure_error_stops: 0 }), { kind: "not-verifiable", label: "Accepted · no readback" }],
  ])("%s", (_name, response, expected) => {
    expect(run("camera.capture", ctx({ payload: { exposure: 1 }, response }))).toEqual(expected);
  });

  it("reports honest progress while the capture request is open", () => {
    const exposing = status({ camera: { cooling: false, temperature: null, status: "exposing", progress: 0.35 } });
    expect(plain(captureProgress(exposing, 120)?.label ?? "")).toBe("Exposing · est. 42 of 120 s");
    expect(captureProgress(exposing, 120)).toMatchObject({ fraction: 0.35, estimate: true });
    const processing = status({ camera: { cooling: false, temperature: null, status: "processing" } });
    expect(captureProgress(processing, 120)?.label).toBe("Processing frame");
    expect(captureProgress(status({ camera: { cooling: false, temperature: null, status: "idle" } }), 120)).toBeNull();
  });
});

describe("equipment.connect: a new connection_id", () => {
  const camera = (id: string | null, connected = true) => status({ camera: { cooling: false, temperature: null, connected, connection_id: id } });

  it.each<[string, Partial<VerifyContext> & { state?: EquipmentState; elapsed?: number }, ReturnType<typeof summary>]>([
    ["the response's connection appears", { response: { connection_id: "B" }, state: camera("B") }, { kind: "verified", label: "Connected" }],
    ["status still shows the old connection", { response: { connection_id: "B" }, baseline: camera("A"), state: camera("A") }, { kind: "pending", progress: null }],
    ["not connected yet", { response: { connection_id: "B" }, state: camera(null, false) }, { kind: "pending", progress: null }],
    ["the 5 s window closes", { response: { connection_id: "B" }, state: camera("A"), elapsed: CONNECT_WINDOW_MS }, { kind: "timeout", label: "Accepted, not confirmed after 5 s" }],
    ["device_health carries the id when the block does not", { payload: { equipment_type: "mount" }, response: { connection_id: "M2" }, state: status({ device_health: { mount: { connected: true, connection_id: "M2" } } }) }, { kind: "verified", label: "Connected" }],
    ["an unknown kind cannot be checked", { payload: { equipment_type: "toaster" } }, { kind: "not-verifiable", label: "Accepted · no readback" }],
  ])("%s", (_name, partial, expected) => {
    expect(run("equipment.connect", ctx({ payload: { equipment_type: "camera" }, ...partial }))).toEqual(expected);
  });

  it.each<[string, Partial<VerifyContext> & { state?: EquipmentState; elapsed?: number }, ReturnType<typeof summary>]>([
    ["late: a connection id other than the baseline's", { baseline: camera("A"), state: camera("B"), elapsed: 60_000 }, { kind: "verified", label: "Connected" }],
    ["late: still the baseline's id", { baseline: camera("A"), state: camera("A"), elapsed: 60_000 }, { kind: "pending", progress: null }],
    ["late: connected with no baseline at all", { baseline: null, state: camera("B"), elapsed: 60_000 }, { kind: "verified", label: "Connected" }],
    ["late: the 120 s window closes", { baseline: camera("A"), state: camera("A"), elapsed: LATE_WINDOW_MS }, { kind: "timeout", label: "Late verification window closed" }],
  ])("%s", (_name, partial, expected) => {
    expect(run("equipment.connect", ctx({ payload: { equipment_type: "camera" }, response: null, late: true, ...partial }))).toEqual(expected);
  });
});

describe("equipment.disconnect", () => {
  it("verifies when the device block is absent or disconnected", () => {
    expect(run("equipment.disconnect", ctx({ payload: { equipment_type: "focuser" }, state: status({ focuser: null }) }))).toEqual({ kind: "verified", label: "Disconnected" });
    expect(run("equipment.disconnect", ctx({ payload: { equipment_type: "focuser" }, state: status({ focuser: { connected: true, moving: false, position: 1 } }) }))).toEqual({ kind: "pending", progress: null });
  });
});

describe("mount", () => {
  it("slew and abort arrival are not verifiable", () => {
    expect(run("none", ctx({}))).toEqual({ kind: "not-verifiable", label: "Accepted · no readback" });
    expect(run("abort-report", ctx({ response: { status: "stopped", abort_ok: true } }))).toEqual({ kind: "not-verifiable", label: "Accepted · no readback" });
  });

  it("an abort whose own path failed is not a quiet success", () => {
    const v = verify("abort-report", ctx({ response: { status: "stopped", abort_ok: false, abort_error: "driver: AbortSlew failed" } }));
    expect(v).toEqual({ kind: "applied-differently", label: "Abort path reported an error", detail: "driver: AbortSlew failed" });
  });

  const mount = (ra: number, dec: number, extra: Record<string, unknown> = {}) =>
    status({ mount: { tracking: true, ra, dec, frame: "jnow_apparent", ra_j2000: ra, dec_j2000: dec, ...extra } });

  it.each<[string, Partial<VerifyContext> & { state?: EquipmentState; elapsed?: number; receivedAt?: number }, string]>([
    ["sync: J2000 readback equals the target at display precision", { payload: { ra: 5.575, dec: 22.0145, frame: "j2000" }, state: mount(5.575, 22.0145) }, "verified"],
    ["sync: within one display unit", { payload: { ra: 5.575, dec: 22.0145, frame: "j2000" }, state: mount(5.575 + 0.05 / 3600, 22.0145 + 0.5 / 3600) }, "verified"],
    ["sync: across 0h", { payload: { ra: 23.99999, dec: 0, frame: "j2000" }, state: mount(0.000001, 0) }, "verified"],
    ["sync: 1′ off, before the snapshot settles", { payload: { ra: 5.575, dec: 22, frame: "j2000" }, state: mount(5.575, 22 + 1 / 60), receivedAt: T0 + 500, elapsed: 600 }, "pending"],
    ["sync: 1′ off, settled", { payload: { ra: 5.575, dec: 22, frame: "j2000" }, state: mount(5.575, 22 + 1 / 60), receivedAt: T0 + SETTLE_MS, elapsed: SETTLE_MS }, "applied-differently"],
    ["sync: J2000 asked, no J2000 readback, native frame is JNow", { payload: { ra: 5.575, dec: 22, frame: "j2000" }, state: mount(5.575, 22, { ra_j2000: null, dec_j2000: null }) }, "pending"],
    ["sync: native frame", { payload: { ra: 5.575, dec: 22, frame: "mount" }, state: mount(5.575, 22, { ra_j2000: 1, dec_j2000: 1 }) }, "verified"],
  ])("%s", (_name, partial, kind) => {
    expect(verify("mount.sync", ctx(partial)).kind).toBe(kind);
  });

  it("set_tracking matches within 3 s", () => {
    expect(run("mount.set_tracking", ctx({ payload: { enabled: false }, state: mount(1, 1, { tracking: false }) }))).toEqual({ kind: "verified", label: "Tracking off" });
    expect(run("mount.set_tracking", ctx({ payload: { enabled: false }, state: mount(1, 1), elapsed: 2_999 }))).toEqual({ kind: "pending", progress: null });
  });

  it("park reports Parking while slewing, then Parked", () => {
    expect(run("mount.park", ctx({ state: mount(1, 1, { slewing: true, parked: false }) }))).toEqual({ kind: "pending", progress: "Parking" });
    expect(run("mount.park", ctx({ state: mount(1, 1, { slewing: false, parked: true }) }))).toEqual({ kind: "verified", label: "Parked" });
  });
});

describe("focuser moves", () => {
  const focuser = (position: number | null, moving: boolean | null) => status({ focuser: { connected: true, position, moving } });

  it.each<[string, Partial<VerifyContext> & { state?: EquipmentState; elapsed?: number; receivedAt?: number }, ReturnType<typeof summary>]>([
    ["moving is the in-progress signal", { state: focuser(12_000, true) }, { kind: "pending", progress: "Moving" }],
    ["at rest at the target", { state: focuser(12_500, false) }, { kind: "verified", label: "At 12 500 steps" }],
    ["still at the start: the move has not shown up yet", { baseline: focuser(12_000, false), state: focuser(12_000, false), receivedAt: T0 + 10_000, elapsed: 10_000 }, { kind: "pending", progress: null }],
    ["at rest elsewhere, settled", { baseline: focuser(12_000, false), state: focuser(12_480, false), receivedAt: T0 + SETTLE_MS, elapsed: SETTLE_MS }, { kind: "applied-differently", label: "At 12 480 steps (asked 12 500 steps)" }],
    ["at rest elsewhere, too soon to tell", { baseline: focuser(12_000, false), state: focuser(12_480, false), receivedAt: T0 + 1_000, elapsed: 1_000 }, { kind: "pending", progress: null }],
    ["moving unknown (null) is not idle", { state: focuser(12_500, null) }, { kind: "pending", progress: null }],
  ])("absolute: %s", (_name, partial, expected) => {
    expect(run("focuser.move_absolute", ctx({ payload: { position: 12_500 }, ...partial }))).toEqual(expected);
  });

  it("relative: verifies start + steps when the start was known", () => {
    const c = ctx({ payload: { steps: -200 }, baseline: focuser(12_000, false), state: focuser(11_800, false) });
    expect(run("focuser.move_relative", c)).toEqual({ kind: "verified", label: "At 11 800 steps" });
  });

  it.each([
    ["no baseline", null],
    ["the focuser was moving", focuser(12_000, true)],
    ["the position was unknown", focuser(null, false)],
  ])("relative: not verifiable when %s", (_name, baseline) => {
    const v = verify("focuser.move_relative", ctx({ payload: { steps: 50 }, baseline, state: focuser(12_050, false) }));
    expect(v.kind).toBe("not-verifiable");
  });

  it("abort: moving === false within 3 s, and a failed abort path shows", () => {
    expect(run("focuser.abort", ctx({ response: { abort_ok: true }, state: focuser(12_100, false) }))).toEqual({ kind: "verified", label: "Stopped" });
    expect(run("focuser.abort", ctx({ response: { abort_ok: true }, state: focuser(12_100, true), elapsed: QUICK_WINDOW_MS }))).toEqual({ kind: "timeout", label: "Accepted, not confirmed after 3 s" });
    expect(verify("focuser.abort", ctx({ response: { abort_ok: false, abort_error: "Halt timed out" }, state: focuser(1, true) })).kind).toBe("applied-differently");
  });
});

describe("filter wheel, guider, e-stop, resume blocks, autofocus", () => {
  it("filter change: Changing filter, then the verified slot", () => {
    const wheel = (extra: Record<string, unknown>) => status({ filter_wheel: { connected: true, ...extra } });
    expect(run("filter_wheel.change", ctx({ payload: { slot: 2 }, state: wheel({ moving: true }) }))).toEqual({ kind: "pending", progress: "Changing filter" });
    expect(run("filter_wheel.change", ctx({ payload: { slot: 2 }, state: wheel({ moving: false, slot: 2, filter: "Ha", verified: true }) }))).toEqual({ kind: "verified", label: "Filter Ha" });
    const arrived = wheel({ moving: false, slot: 2, filter: "Ha", verified: true });
    expect(run("filter_wheel.change", ctx({ payload: { slot: 2 }, state: {
      ...arrived, focuser: { moving: true, position: 25001 },
    } }))).toEqual({ kind: "pending", progress: null });
    expect(run("filter_wheel.change", ctx({ payload: { name: "ha" }, state: wheel({ moving: false, slot: 2, filter: "Ha", verified: false }) }))).toEqual({ kind: "pending", progress: null });
  });

  it("guider start: Calibrating, then Guiding", () => {
    expect(run("guider.start", ctx({ state: status({ guiding: { state: "calibrating" } }) }))).toEqual({ kind: "pending", progress: "Calibrating" });
    expect(run("guider.start", ctx({ state: status({ guider: { state: "guiding" } }) }))).toEqual({ kind: "verified", label: "Guiding" });
  });

  it("e-stop: the report is the result", () => {
    expect(run("equipment.estop", ctx({ response: { status: "stopped", results: [] } }))).toEqual({ kind: "verified", label: "Stopped" });
    const partial = verify("equipment.estop", ctx({ response: { status: "partial", results: [{ kind: "mount", ok: true }, { kind: "focuser", ok: false }] } }));
    expect(partial).toEqual({ kind: "applied-differently", label: "Partial stop", detail: "Not confirmed: focuser" });
  });

  it("resume block: gone from /status", () => {
    const blocks = (ids: string[]) => status({ resume_blocks: ids.map((id) => ({ id, kind: { kind: "estop" }, raised_at: "", reason: "" })) });
    expect(run("equipment.clear_resume_block", ctx({ payload: { id: "b1" }, state: blocks(["b2"]) }))).toEqual({ kind: "verified", label: "Cleared" });
    expect(run("equipment.clear_resume_block", ctx({ payload: { id: "b1" }, state: blocks(["b1"]) }))).toEqual({ kind: "pending", progress: null });
  });

  it.each([
    ["Converged", "verified"],
    ["Failed", "applied-differently"],
    ["Aborted", "applied-differently"],
    ["Settling", "not-verifiable"],
  ])("autofocus run state %s → %s", (state, kind) => {
    expect(verify("focus.run", ctx({ response: { run_id: "r", state } })).kind).toBe(kind);
  });

  it("response-is-result verifiers verify at once", () => {
    expect(run("response", ctx({ response: { cameras: [] } }))).toEqual({ kind: "verified", label: "Result received" });
  });
});

describe("late mode (after Indeterminate)", () => {
  it("only a verified verdict counts", () => {
    const focuser = status({ focuser: { connected: true, position: 12_480, moving: false } });
    const c = ctx({ payload: { position: 12_500 }, response: null, late: true, baseline: status({ focuser: { connected: true, position: 12_000, moving: false } }), state: focuser, receivedAt: T0 + 60_000, elapsed: 60_000 });
    expect(verify("focuser.move_absolute", c)).toEqual({ kind: "pending", progress: null });
  });

  it("uses the 120 s window for every verifier", () => {
    for (const id of Object.keys(VERIFIERS) as VerifierId[]) expect(windowFor(id, true)).toBe(LATE_WINDOW_MS);
  });
});

describe("the verifier table", () => {
  it("has a non-negative window for every verifier", () => {
    for (const id of Object.keys(VERIFIERS) as VerifierId[]) expect(VERIFIERS[id].windowMs).toBeGreaterThanOrEqual(0);
  });

  it("keeps the plan's windows", () => {
    expect(windowFor("equipment.connect")).toBe(5_000);
    expect(windowFor("mount.set_tracking")).toBe(3_000);
    expect(windowFor("focuser.abort")).toBe(3_000);
    expect(windowFor("camera.capture")).toBe(0);
  });
});
