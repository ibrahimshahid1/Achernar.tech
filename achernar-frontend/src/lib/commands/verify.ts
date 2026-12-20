/*
 * Per-command verification (redesign plan 4.5, "Verification per command").
 *
 * A verifier is a pure function of the request, the accepted response, the
 * latest status snapshot and the time since acceptance. It never reads the
 * clock and never trusts stale status: "Normal requires positive evidence"
 * (plan 4.2, rule 2), and a stale snapshot is not evidence of anything.
 *
 * Verdicts:
 * - `pending`: keep watching. With `progress` the record shows In progress,
 *   which only happens where an honest signal exists (camera exposing,
 *   focuser.moving, a filter change, a park).
 * - `verified`, `applied-differently`, `not-verifiable`, `timeout`: terminal.
 *
 * After an Indeterminate outcome the same verifier runs in `late` mode for up
 * to 120 s and only a `verified` counts (plan 4.5, rule 4). Everything else
 * in late mode reads as pending, then `timeout` ends the watch.
 */

import type { CamParam, CaptureResult } from "../../api/achernar";
import type { EquipmentState } from "../../types/achernar";
import { formatAge, formatDec, formatExposure, formatEstimatedProgress, formatNumber, formatRA, formatSteps, withUnit } from "../format";
import { normaliseKind, type DeviceKind } from "./daemonErrors";

/** A `/status` snapshot as the status store holds it. `fresh` is `freshEquipmentStatus`'s verdict. */
export interface StatusSnapshot {
  state: EquipmentState;
  fresh: boolean;
  /** When this page received it (ms, the store's clock). */
  receivedAt: number;
}

export interface VerifyContext {
  action: string;
  payload: Readonly<Record<string, unknown>>;
  /** The accepted response payload. Null while watching after Indeterminate. */
  response: Readonly<Record<string, unknown>> | null;
  /**
   * The fresh status when the request was made; null when none was fresh.
   * Needed for "a new connection_id" and for a relative move's start.
   */
  baseline: EquipmentState | null;
  /** The latest snapshot. Ignored unless `fresh`. */
  status: StatusSnapshot | null;
  /** When watching started: acceptance, or the Indeterminate outcome. */
  since: number;
  now: number;
  /** Watching after Indeterminate (Verified · late). */
  late?: boolean;
  /** `camera.set_parameter`: a re-read of `camera.parameters` taken after the response. */
  parameters?: readonly CamParam[] | null;
  /** `camera.set_parameter`: the control as the page knew it when sending (kind, step, choices, unit). */
  control?: CamParam | null;
  /**
   * `camera.start_stream` stage 2. True once a fresh preview frame arrived,
   * false while this page watches for one, undefined when it cannot watch
   * (no preview path), in which case stage 1 alone verifies.
   */
  freshFrame?: boolean;
}

export interface Progress {
  label: string;
  /** 0..1 when known. */
  fraction: number | null;
  /** A wall-clock estimate, drawn hatched (plan 4.8). */
  estimate: boolean;
}

export type Verdict =
  | { kind: "pending"; progress: Progress | null }
  | { kind: "verified"; label: string; detail?: string }
  | { kind: "applied-differently"; label: string; detail?: string }
  | { kind: "not-verifiable"; label: string; detail?: string }
  | { kind: "timeout"; label: string; detail?: string };

/** The late-verification window after Indeterminate (plan 4.5, rule 4). */
export const LATE_WINDOW_MS = 120_000;
/** A connect must show its new connection id this soon after the response (plan 4.5 table). */
export const CONNECT_WINDOW_MS = 5_000;
/** `mount.set_tracking` and `focuser.abort` (plan 4.5 table). */
export const QUICK_WINDOW_MS = 3_000;
/** How long after stage 1 a started stream waits for its first fresh frame before verifying without one. */
export const FIRST_FRAME_GRACE_MS = 5_000;
/**
 * A snapshot received this long after acceptance reflects the command. Only
 * then can "moved, but somewhere else" be told from "not moved yet" (1 Hz
 * poll plus margin).
 */
export const SETTLE_MS = 3_000;
/** `camera.capture`: at or above this the daemon warns (`api/camera.rs`, `exposure_error_stops.abs() >= 0.25`). */
export const EXPOSURE_WARNING_STOPS = 0.25;

/** "Accepted · no readback" (plan 4.5). */
export const NO_READBACK = "Accepted · no readback";

const pending = (progress: Progress | null = null): Verdict => ({ kind: "pending", progress });

interface Verifier {
  /** How long to wait for evidence after acceptance. 0: the response is the result. */
  windowMs: number;
  check(ctx: VerifyContext, state: EquipmentState | null): Verdict;
}

// ── Helpers ──────────────────────────────────────────────────────────────

function freshState(ctx: VerifyContext): EquipmentState | null {
  return ctx.status && ctx.status.fresh ? ctx.status.state : null;
}

/** The snapshot was taken well after acceptance, so a mismatch is an outcome, not lag. */
function settled(ctx: VerifyContext): boolean {
  return ctx.status !== null && ctx.status.receivedAt - ctx.since >= SETTLE_MS;
}

function num(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

function str(value: unknown): string | null {
  return typeof value === "string" && value.length > 0 ? value : null;
}

/** The `/status` block for a kind; the guider is published as `guiding` and `guider`. */
function deviceBlock(state: EquipmentState, kind: DeviceKind): { connected?: boolean; connection_id?: string | null } | null {
  const block = kind === "guider" ? (state.guiding ?? state.guider) : (state as unknown as Record<string, unknown>)[kind];
  return block !== null && typeof block === "object" ? (block as { connected?: boolean; connection_id?: string | null }) : null;
}

function connectionOf(state: EquipmentState, kind: DeviceKind): { connected: boolean; id: string | null } {
  const block = deviceBlock(state, kind);
  const health = state.device_health?.[kind];
  const connected = block?.connected === true || health?.connected === true;
  const id = str(block?.connection_id) ?? str(health?.connection_id);
  return { connected, id };
}

function responseVerdict(label: string): Verifier {
  return { windowMs: 0, check: () => ({ kind: "verified", label }) };
}

/** A status field that must reach a value; `progress` reports honest intermediate signals. */
function statusField(
  windowMs: number,
  read: (state: EquipmentState, ctx: VerifyContext) => { done: boolean; label: string } | null,
  progress?: (state: EquipmentState) => Progress | null,
): Verifier {
  return {
    windowMs,
    check(ctx, state) {
      if (!state) return pending();
      const result = read(state, ctx);
      if (result?.done) return { kind: "verified", label: result.label };
      return pending(progress?.(state) ?? null);
    },
  };
}

/** Abort bodies report the abort path's own result (`api/equipment.rs` `abort`). */
function abortFailed(response: Readonly<Record<string, unknown>> | null): Verdict | null {
  if (response?.abort_ok !== false) return null;
  const reason = str(response.abort_error);
  return { kind: "applied-differently", label: "Abort path reported an error", ...(reason ? { detail: reason } : {}) };
}

// ── Camera ───────────────────────────────────────────────────────────────

function decimalsForStep(step: number): number {
  if (!(step > 0) || step >= 1) return 0;
  return Math.min(6, Math.ceil(-Math.log10(step) - 1e-9));
}

function controlValue(control: Pick<CamParam, "kind" | "step" | "choices" | "unit">, value: number): string {
  if (control.kind === "selection") return control.choices?.[Math.round(value)] ?? `choice ${value}`;
  if (control.kind === "bool") return value > 0.5 ? "on" : "off";
  const digits = formatNumber(value, { decimals: decimalsForStep(control.step) });
  const unit = control.unit ?? (control.kind === "msec" ? "ms" : control.kind === "percent" ? "%" : "");
  return withUnit(digits, unit || undefined);
}

const setParameter: Verifier = {
  windowMs: 5_000,
  check(ctx) {
    const name = str(ctx.payload.name);
    const requested = num(ctx.payload.value);
    if (!name || requested === null) return { kind: "not-verifiable", label: NO_READBACK, detail: "The request named no control or value." };

    // Prefer the fresh re-read; the response's `applied_value` is the
    // daemon's own read-back of the camera, which is evidence too.
    const reread = ctx.parameters?.find((p) => p.name === name) ?? null;
    const meta = reread ?? ctx.control ?? null;
    const applied = reread ? num(reread.current) : num(ctx.response?.applied_value) ?? num(ctx.response?.value);
    if (applied === null) return pending();
    if (!meta) {
      return applied === requested
        ? { kind: "verified", label: `Applied ${formatNumber(applied, { decimals: 0 })}` }
        : pending();
    }

    const exact = meta.kind === "selection" || meta.kind === "bool";
    // Numeric controls verify within ±step/2; selections on the exact index.
    const tolerance = exact ? 0 : Math.max(0, meta.step) / 2;
    const matches = Math.abs(applied - requested) <= tolerance + 1e-9;
    const appliedText = controlValue(meta, applied);
    return matches
      ? { kind: "verified", label: `Applied ${appliedText}` }
      : { kind: "applied-differently", label: `Applied ${appliedText} (asked ${controlValue(meta, requested)})` };
  },
};

const startStream: Verifier = {
  windowMs: 10_000,
  check(ctx, state) {
    if (state?.camera?.streaming !== true) return pending();
    // Stage 1 holds. Frame arrival is its own freshness chip (plan 4.1), so a
    // missing frame delays the verdict briefly but never fails the command;
    // the "No preview frames" alert takes over after 10 s (plan 4.7).
    if (ctx.freshFrame === true) return { kind: "verified", label: "Live view on · receiving" };
    if (ctx.freshFrame === undefined) return { kind: "verified", label: "Live view on" };
    if (ctx.now - ctx.since < FIRST_FRAME_GRACE_MS) {
      return pending({ label: "Live view on · waiting for frames", fraction: null, estimate: false });
    }
    return { kind: "verified", label: "Live view on · no fresh frame yet" };
  },
};

const streamStopped = statusField(5_000, (state) =>
  state.camera?.streaming === false ? { done: true, label: "Live view off" } : null);

/** "Exposing · est. 42 of 120 s" from the camera's wall-clock `progress` (plan 4.3). */
export function captureProgress(state: EquipmentState | null, exposureSeconds: number | null): Progress | null {
  const camera = state?.camera;
  if (!camera) return null;
  if (camera.status === "exposing" || (camera.status === undefined && camera.exposing === true)) {
    const fraction = num(camera.progress);
    const total = num(camera.exposure_s) ?? exposureSeconds;
    const label = fraction !== null && total !== null
      ? `Exposing · ${formatEstimatedProgress(fraction * total, total)}`
      : "Exposing";
    return { label, fraction, estimate: true };
  }
  if (camera.status === "downloading") return { label: "Downloading", fraction: null, estimate: false };
  if (camera.status === "processing") return { label: "Processing frame", fraction: null, estimate: false };
  return null;
}

const capture: Verifier = {
  windowMs: 0,
  check(ctx) {
    const result = ctx.response as Partial<CaptureResult> | null;
    const assets = result && Array.isArray(result.assets) ? result.assets : [];
    if (!result || result.status !== "committed" || assets.length === 0 || !assets.every((a) => str(a?.sha256))) {
      return { kind: "not-verifiable", label: NO_READBACK, detail: "The reply carries no committed bundle with checksums." };
    }
    const meta = result.metadata;
    const delivered = num(meta?.exposure);
    const requested = num(meta?.requested_exposure) ?? num(ctx.payload.exposure);
    // The daemon sends 0.0 when its stops figure is not finite, which happens
    // only when the delivered exposure is missing or non-positive.
    if (delivered === null || delivered <= 0 || requested === null || requested <= 0) {
      return { kind: "not-verifiable", label: NO_READBACK, detail: "The camera did not report the delivered exposure." };
    }
    const stops = num(meta?.exposure_error_stops) ?? Math.log2(delivered / requested);
    const applied = meta?.shutter && meta.shutter.toLowerCase() !== "bulb" ? formatExposure(meta.shutter) : formatExposure(delivered);
    return Math.abs(stops) < EXPOSURE_WARNING_STOPS
      ? { kind: "verified", label: `Applied ${applied}` }
      : { kind: "applied-differently", label: `Applied ${applied} (asked ${formatExposure(requested)})` };
  },
};

// ── Equipment ────────────────────────────────────────────────────────────

const connect: Verifier = {
  windowMs: CONNECT_WINDOW_MS,
  check(ctx, state) {
    const kind = normaliseKind(ctx.payload.equipment_type);
    if (!kind) return { kind: "not-verifiable", label: NO_READBACK, detail: "Unknown equipment type." };
    if (!state) return pending();
    const now = connectionOf(state, kind);
    if (!now.connected || !now.id) return pending();
    // The response names the connection it made; after Indeterminate there is
    // no response, so any connection id other than the one before counts.
    const expected = str(ctx.response?.connection_id);
    if (expected) return now.id === expected ? { kind: "verified", label: "Connected" } : pending();
    const before = ctx.baseline ? connectionOf(ctx.baseline, kind).id : null;
    return now.id !== before ? { kind: "verified", label: "Connected" } : pending();
  },
};

const disconnect = statusField(5_000, (state, ctx) => {
  const kind = normaliseKind(ctx.payload.equipment_type);
  if (!kind) return null;
  return connectionOf(state, kind).connected ? null : { done: true, label: "Disconnected" };
});

const estop: Verifier = {
  windowMs: 0,
  check(ctx) {
    const status = str(ctx.response?.status);
    if (status === "stopped") return { kind: "verified", label: "Stopped" };
    if (status === "partial") {
      const raw = ctx.response?.results;
      const results = Array.isArray(raw) ? (raw as Array<{ kind?: string; ok?: boolean } | null>) : [];
      const failed = results.filter((r) => r?.ok === false).map((r) => r?.kind ?? "device");
      return { kind: "applied-differently", label: "Partial stop", ...(failed.length ? { detail: `Not confirmed: ${failed.join(", ")}` } : {}) };
    }
    return { kind: "not-verifiable", label: NO_READBACK };
  },
};

const clearResumeBlock = statusField(5_000, (state, ctx) => {
  const id = str(ctx.payload.id);
  if (!id || !Array.isArray(state.resume_blocks)) return null;
  return state.resume_blocks.some((b) => b.id === id) ? null : { done: true, label: "Cleared" };
});

// ── Mount ────────────────────────────────────────────────────────────────

/** One display unit: 0.1 s of RA, 1″ of Dec (`formatRA`/`formatDec` defaults). */
const RA_UNIT_H = 0.1 / 3600;
const DEC_UNIT_DEG = 1 / 3600;

const sync: Verifier = {
  windowMs: 5_000,
  check(ctx, state) {
    const ra = num(ctx.payload.ra);
    const dec = num(ctx.payload.dec);
    if (ra === null || dec === null) return { kind: "not-verifiable", label: NO_READBACK };
    const mount = state?.mount;
    if (!mount) return pending();
    // Compare in the frame the request used. "mount" (or none) is native.
    const frame = str(ctx.payload.frame) ?? "mount";
    let readRa: number | null = null;
    let readDec: number | null = null;
    if (frame === "j2000") {
      readRa = num(mount.ra_j2000) ?? (mount.frame === "j2000" ? num(mount.ra) : null);
      readDec = num(mount.dec_j2000) ?? (mount.frame === "j2000" ? num(mount.dec) : null);
    } else if (frame === "jnow") {
      if (mount.frame === "jnow_apparent" || mount.frame === "jnow_mean") {
        readRa = num(mount.ra);
        readDec = num(mount.dec);
      }
    } else {
      readRa = num(mount.ra);
      readDec = num(mount.dec);
    }
    if (readRa === null || readDec === null) return pending();
    const epoch = frame === "j2000" || mount.frame === "j2000" ? "J2000"
      : mount.frame === "jnow_apparent" ? "JNow (apparent)"
      : mount.frame === "jnow_mean" ? "JNow (mean)" : "mount native · unknown epoch";
    const dRa = Math.abs(((readRa - ra + 36) % 24) - 12);
    // "Equals the target at display precision": within one display unit, so
    // a value on a rounding boundary is not reported as a mismatch.
    if (dRa <= RA_UNIT_H + 1e-12 && Math.abs(readDec - dec) <= DEC_UNIT_DEG + 1e-12) {
      return { kind: "verified", label: `At ${epoch} · ${formatRA(readRa)} ${formatDec(readDec)}` };
    }
    return settled(ctx)
      ? { kind: "applied-differently", label: `Reads ${epoch} · ${formatRA(readRa)} ${formatDec(readDec)} (asked ${formatRA(ra)} ${formatDec(dec)})` }
      : pending();
  },
};

const setTracking = statusField(QUICK_WINDOW_MS, (state, ctx) =>
  typeof ctx.payload.enabled === "boolean" && state.mount?.tracking === ctx.payload.enabled
    ? { done: true, label: ctx.payload.enabled ? "Tracking on" : "Tracking off" }
    : null);

const setTrackingRate = statusField(QUICK_WINDOW_MS, (state, ctx) =>
  str(ctx.payload.rate) && state.mount?.tracking_rate === ctx.payload.rate
    ? { done: true, label: `Rate ${ctx.payload.rate}` }
    : null);

const setGuideRates = statusField(QUICK_WINDOW_MS, (state, ctx) => {
  const ra = num(ctx.payload.ra_arcsec_s);
  const dec = num(ctx.payload.dec_arcsec_s);
  const readRa = num(state.mount?.guide_rate_ra_arcsec_s);
  const readDec = num(state.mount?.guide_rate_dec_arcsec_s);
  if (ra === null || dec === null || readRa === null || readDec === null) return null;
  return Math.abs(readRa - ra) <= 0.005 && Math.abs(readDec - dec) <= 0.005 ? { done: true, label: "Guide rates set" } : null;
});

const mountMoving = (label: string) => (state: EquipmentState): Progress | null =>
  state.mount?.slewing === true ? { label, fraction: null, estimate: false } : null;

const park = statusField(180_000, (state) => (state.mount?.parked === true ? { done: true, label: "Parked" } : null), mountMoving("Parking"));
const unpark = statusField(30_000, (state) => (state.mount?.parked === false ? { done: true, label: "Unparked" } : null));
const findHome = statusField(180_000, (state) => (state.mount?.at_home === true ? { done: true, label: "At home" } : null), mountMoving("Finding home"));

const notVerifiable: Verifier = { windowMs: 0, check: () => ({ kind: "not-verifiable", label: NO_READBACK }) };

const abortReport: Verifier = {
  windowMs: 0,
  check: (ctx) => abortFailed(ctx.response) ?? { kind: "not-verifiable", label: NO_READBACK },
};

// ── Focuser ──────────────────────────────────────────────────────────────

/** A focuser at rest with a known position: the start of a relative move. */
function restingPosition(state: EquipmentState | null): number | null {
  const focuser = state?.focuser;
  return focuser && focuser.moving === false ? num(focuser.position) : null;
}

function focuserMove(target: (ctx: VerifyContext) => number | null, whenUnknown: string): Verifier {
  return {
    windowMs: 120_000,
    check(ctx, state) {
      const goal = target(ctx);
      if (goal === null) return { kind: "not-verifiable", label: NO_READBACK, detail: whenUnknown };
      const focuser = state?.focuser;
      if (!focuser) return pending();
      if (focuser.moving === true) return pending({ label: "Moving", fraction: null, estimate: false });
      const position = num(focuser.position);
      if (focuser.moving !== false || position === null) return pending();
      if (position === goal) return { kind: "verified", label: `At ${formatSteps(goal)}` };
      // At rest elsewhere. Still at the start means the move has not shown up
      // yet; anywhere else, once the snapshot postdates the command, it ended
      // somewhere other than asked.
      const start = restingPosition(ctx.baseline);
      if (start !== null && position === start) return pending();
      return settled(ctx)
        ? { kind: "applied-differently", label: `At ${formatSteps(position)} (asked ${formatSteps(goal)})` }
        : pending();
    },
  };
}

const moveAbsolute = focuserMove((ctx) => num(ctx.payload.position), "The request named no position.");
const moveRelative = focuserMove((ctx) => {
  const steps = num(ctx.payload.steps);
  const start = restingPosition(ctx.baseline);
  return steps === null || start === null ? null : start + steps;
}, "Start position unknown, so the end position cannot be checked.");

const focuserAbort: Verifier = {
  windowMs: QUICK_WINDOW_MS,
  check(ctx, state) {
    const failed = abortFailed(ctx.response);
    if (failed) return failed;
    return state?.focuser?.moving === false ? { kind: "verified", label: "Stopped" } : pending();
  },
};

const setTempComp = statusField(QUICK_WINDOW_MS, (state, ctx) =>
  typeof ctx.payload.enabled === "boolean" && state.focuser?.temp_comp === ctx.payload.enabled
    ? { done: true, label: ctx.payload.enabled ? "Compensation on" : "Compensation off" }
    : null);

const focuserPositionSet = statusField(QUICK_WINDOW_MS, (state, ctx) => {
  const position = num(ctx.payload.position);
  return position !== null && state.focuser?.position === position ? { done: true, label: `At ${formatSteps(position)}` } : null;
});

// ── Filter wheel and guider ──────────────────────────────────────────────

const filterChange = statusField(
  60_000,
  (state, ctx) => {
    const wheel = state.filter_wheel;
    if (!wheel || wheel.moving !== false || wheel.verified !== true || state.busy?.filter_changing
      || state.focuser?.moving || state.focuser?.settling) return null;
    const slot = num(ctx.payload.slot);
    const name = str(ctx.payload.name);
    const hit = slot !== null ? wheel.slot === slot : name !== null && wheel.filter?.toLowerCase() === name.trim().toLowerCase();
    return hit ? { done: true, label: wheel.filter ? `Filter ${wheel.filter}` : `Slot ${(wheel.slot ?? 0) + 1}` } : null;
  },
  (state) => (state.filter_wheel?.moving === true ? { label: "Changing filter", fraction: null, estimate: false } : null),
);

function guiderState(state: EquipmentState): string | null {
  return (state.guiding ?? state.guider)?.state ?? null;
}

function guiderReaches(windowMs: number, target: string, label: string, progress?: (s: EquipmentState) => Progress | null): Verifier {
  return statusField(windowMs, (state) => (guiderState(state) === target ? { done: true, label } : null), progress);
}

const guiderStart = guiderReaches(300_000, "guiding", "Guiding", (state) => {
  const s = guiderState(state);
  if (s === "calibrating") return { label: "Calibrating", fraction: null, estimate: false };
  if ((state.guiding ?? state.guider)?.settling === true) return { label: "Settling", fraction: null, estimate: false };
  return null;
});

// ── Autofocus ────────────────────────────────────────────────────────────

/** `POST /focus/run` answers when the sweep ends; its `state` is the result (Debug strings, `focus_agent.rs`). */
const focusRun: Verifier = {
  windowMs: 0,
  check(ctx) {
    const state = str(ctx.response?.state);
    if (state === "Converged") return { kind: "verified", label: "Converged" };
    if (state === "Failed") return { kind: "applied-differently", label: "Autofocus failed" };
    if (state === "Aborted") return { kind: "applied-differently", label: "Autofocus aborted" };
    return { kind: "not-verifiable", label: NO_READBACK, ...(state ? { detail: `Run ended in state ${state}` } : {}) };
  },
};

// ── Table ────────────────────────────────────────────────────────────────

export const VERIFIERS = {
  "equipment.connect": connect,
  "equipment.disconnect": disconnect,
  "equipment.estop": estop,
  "equipment.clear_resume_block": clearResumeBlock,
  "camera.set_parameter": setParameter,
  "camera.start_stream": startStream,
  "camera.stream_stopped": streamStopped,
  "camera.abort_exposure": statusField(10_000, (state) => {
    const camera = state.camera;
    if (camera?.status === "error") return null;
    return camera?.exposing === false || camera?.exposure_abortable === false
      ? { done: true, label: "Exposure no longer abortable" } : null;
  }),
  "camera.capture": capture,
  "mount.sync": sync,
  "mount.set_tracking": setTracking,
  "mount.set_tracking_rate": setTrackingRate,
  "mount.set_guide_rates": setGuideRates,
  "mount.park": park,
  "mount.unpark": unpark,
  "mount.find_home": findHome,
  "focuser.move_absolute": moveAbsolute,
  "focuser.move_relative": moveRelative,
  "focuser.abort": focuserAbort,
  "focuser.set_tempcomp": setTempComp,
  "focuser.position_set": focuserPositionSet,
  "filter_wheel.change": filterChange,
  "guider.start": guiderStart,
  "guider.stop": guiderReaches(10_000, "stopped", "Guiding stopped"),
  "guider.pause": guiderReaches(10_000, "paused", "Paused"),
  "guider.resume": guiderReaches(30_000, "guiding", "Guiding"),
  "focus.run": focusRun,
  /** The response is the result (discovery report, COC writes, profile imports). */
  response: responseVerdict("Result received"),
  /** Accepted is all that can be said (slew arrival, mount abort, autofocus abort). */
  none: notVerifiable,
  /** An abort whose body reports the abort path's own result. */
  "abort-report": abortReport,
} as const satisfies Record<string, Verifier>;

export type VerifierId = keyof typeof VERIFIERS;

export function isVerifierId(value: unknown): value is VerifierId {
  return typeof value === "string" && Object.hasOwn(VERIFIERS, value);
}

/** The verifier's evidence window, or the late window after Indeterminate. */
export function windowFor(id: VerifierId, late = false): number {
  return late ? LATE_WINDOW_MS : VERIFIERS[id].windowMs;
}

/** "Accepted, not confirmed after 3 s" (plan 4.5). */
export function notConfirmedLabel(windowMs: number): string {
  return `Accepted, not confirmed after ${formatAge(windowMs)}`;
}

/**
 * Runs one verifier. Stale snapshots are dropped before the verifier sees
 * them. Past the window, a pending verdict becomes `timeout`; in late mode,
 * only `verified` survives and `timeout` means "stop watching".
 */
export function verify(id: VerifierId, ctx: VerifyContext): Verdict {
  const verifier = VERIFIERS[id];
  const verdict = verifier.check(ctx, freshState(ctx));
  const window = windowFor(id, ctx.late);
  const elapsed = ctx.now - ctx.since;

  if (ctx.late) {
    if (verdict.kind === "verified") return verdict;
    return elapsed >= window ? { kind: "timeout", label: "Late verification window closed" } : pending();
  }
  if (verdict.kind !== "pending") return verdict;
  return elapsed >= window ? { kind: "timeout", label: notConfirmedLabel(window) } : verdict;
}
