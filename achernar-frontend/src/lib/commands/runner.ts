/*
 * The command runner (redesign plan 4.5, 5.6): the one path every hardware
 * action takes, from a button, the palette or a shortcut.
 *
 *   begin (duplicate block) → send → classify → Accepted → verify against
 *   fresh status until a verdict, or Indeterminate → watch 120 s for a late
 *   verification when /status can show the effect.
 *
 * It wires the M3 pieces together and adds no rules of its own: the registry
 * says how an action is sent and verified, `classify` reads the reply,
 * `verify` reads the evidence, the lifecycle store holds the record.
 *
 * Everything external is injected (`createRunner`), so the tests drive it
 * with fake timers and a fake status source. `runAction` and `stopMotion` use
 * the app's stores and the real API.
 */

import type { StoreApi } from "zustand/vanilla";
import { achernarApi, type CamParam } from "../../api/achernar";
import type { EquipmentState, RelayCommandResult } from "../../types/achernar";
import { currentCommandTransport } from "../capabilities";
import { useStatusStore, refetchStatus } from "../telemetry/statusStore";
import { classify, outcomeFromResult, outcomeFromThrown, type Classification, type CommandOutcome, type Transport } from "./classify";
import { commandStore, isTerminal, type BeginResult, type CommandRecord, type CommandStoreState } from "./lifecycle";
import { actionRegistry, commandInput, type ActionRegistry, type HardwareActionDef } from "./registry";
import { captureProgress, verify, type Progress, type StatusSnapshot, type VerifyContext } from "./verify";

/** How often the runner re-checks time-based windows between status updates. */
export const WATCH_TICK_MS = 250;
/** `camera.set_parameter`: how often to re-read the controls while the verdict is pending. */
export const REREAD_INTERVAL_MS = 1000;

/**
 * Thrown by a custom `send` when it refused before any request left the page
 * (a precondition such as "No camera connected."). It classifies as Not sent,
 * where any other throw is assumed to have reached the daemon.
 */
export class NotSentError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "NotSentError";
  }
}

export interface RunOptions {
  payload?: Readonly<Record<string, unknown>>;
  /** What the control names, for "Requested ISO 800…". */
  subject?: string | null;
  /** The operator chose to send again after an Indeterminate outcome. */
  confirmed?: boolean;
  /**
   * Replaces the default send (`achernarApi.command`). Return the relay or
   * direct result; throw `NotSentError` for a refusal before sending.
   */
  send?: () => Promise<RelayCommandResult>;
  /** Poll a correlated result when the initial reply is lost. Never repeat the command. */
  recovery?: {
    windowMs: number;
    lookup(): Promise<{ result: Record<string, unknown> } | { error: string; code: string | null } | null>;
  };
  /** `camera.set_parameter`: the control as the page knew it (kind, step, choices). */
  control?: CamParam | null;
  /** `camera.set_parameter`: re-read the controls after the reply (readback). */
  readParameters?: () => Promise<CamParam[]>;
  /** `camera.start_stream` stage 2: has a fresh preview frame arrived since the start? Undefined: cannot watch. */
  freshFrame?: () => boolean | undefined;
  /** `camera.capture`: the requested exposure, for "Exposing · est. 42 of 120 s". Defaults to `payload.exposure`. */
  exposureSeconds?: number | null;
}

export type RunHandle =
  | { ok: true; id: string; /** Resolves with the record once the runner stops watching it. */ done: Promise<CommandRecord> }
  | Extract<BeginResult, { ok: false }>;

export interface RunnerDeps {
  store: StoreApi<CommandStoreState>;
  registry: ActionRegistry;
  transport(): Transport;
  /** A `command`-transport action. */
  send(action: string, payload: Record<string, unknown>): Promise<RelayCommandResult>;
  /** A `direct-http` action (autofocus): resolves with the daemon's body, throws its HttpError. */
  sendDirect(def: HardwareActionDef, payload: Record<string, unknown>): Promise<unknown>;
  /** The latest status snapshot, fresh or not; null before any. */
  status(): StatusSnapshot | null;
  subscribeStatus(listener: () => void): () => void;
  /** Ask for a status poll now. */
  refetch(): void;
  now(): number;
  /** A `409 camera_reconnect_required` arrived; `connectionId` is the camera's last known connection. */
  onReconnectRequired?(connectionId: string | null, at: number, message: string | null): void;
}

export interface Runner {
  run(actionId: string, options?: RunOptions): RunHandle;
  /**
   * Stop motion (plan 5.4 item 12): the abort-class actions for every target
   * named, in parallel, each independent of the others and of any other state.
   */
  stopMotion(targets: StopTargets): StopHandle[];
}

export interface StopTargets {
  mount: boolean;
  focuser: boolean;
  /** `focus/abort`, sent even when this tab did not start a sweep. */
  autofocus: boolean;
}

export interface StopHandle {
  action: "mount.abort" | "focuser.abort" | "focus.abort";
  handle: RunHandle;
}

function sameProgress(a: Progress | null, b: Progress | null): boolean {
  return a === b || (a !== null && b !== null && a.label === b.label && a.fraction === b.fraction && a.estimate === b.estimate);
}

export function createRunner(deps: RunnerDeps): Runner {
  const getRecord = (id: string): CommandRecord | undefined => deps.store.getState().records[id];

  async function sendOnce(def: HardwareActionDef, payload: Record<string, unknown>, options: RunOptions): Promise<CommandOutcome> {
    const transport: Transport = def.transport === "direct-http" ? "direct" : deps.transport();
    try {
      if (options.send) return outcomeFromResult(await options.send(), transport);
      if (def.transport === "direct-http") {
        const body = await deps.sendDirect(def, payload);
        return { kind: "response", transport: "direct", status: 200, body: body ?? {} };
      }
      return outcomeFromResult(await deps.send(def.id, payload), transport);
    } catch (error) {
      if (error instanceof NotSentError) return { kind: "not-sent", reason: "validation", message: error.message };
      return outcomeFromThrown(error, { transport });
    }
  }

  /**
   * Watches one record until it settles. Normal mode dispatches verdicts from
   * acceptance; late mode (after Indeterminate) only listens for "verified".
   */
  function watch(
    id: string,
    def: HardwareActionDef,
    payload: Readonly<Record<string, unknown>>,
    options: RunOptions,
    baseline: EquipmentState | null,
    since: number,
    late: boolean,
  ): Promise<void> {
    return new Promise((resolve) => {
      let finished = false;
      let parameters: CamParam[] | null = null;
      let rereading = false;
      let lastReread = Number.NEGATIVE_INFINITY;

      const reread = () => {
        if (!options.readParameters || rereading) return;
        rereading = true;
        lastReread = deps.now();
        options.readParameters()
          .then((controls) => { parameters = controls; })
          // A busy camera (409 camera_busy) or a dropped link leaves the
          // response's own `applied_value` as the only evidence.
          .catch(() => {})
          .finally(() => {
            rereading = false;
            evaluate();
          });
      };

      const finish = () => {
        if (finished) return;
        finished = true;
        unsubscribe();
        clearInterval(timer);
        resolve();
      };

      const evaluate = () => {
        if (finished) return;
        const record = getRecord(id);
        if (!record) return finish();
        if (late ? record.state !== "indeterminate" || record.watchUntil === null : isTerminal(record.state)) return finish();

        const now = deps.now();
        const ctx: VerifyContext = {
          action: def.id,
          payload,
          response: late ? null : record.result,
          baseline,
          status: deps.status(),
          since,
          now,
          late,
          parameters,
          control: options.control ?? null,
          freshFrame: options.freshFrame?.(),
        };
        const verdict = verify(def.verifier, ctx);

        if (late) {
          if (verdict.kind === "verified") {
            deps.store.getState().dispatch(id, { type: "late-verified", label: `Verified · late · ${verdict.label}` });
            return finish();
          }
          if (verdict.kind === "timeout" || now > (record.watchUntil ?? now)) {
            deps.store.getState().dispatch(id, { type: "watch-ended" });
            return finish();
          }
          return;
        }

        if (verdict.kind === "pending") {
          if (verdict.progress && !sameProgress(verdict.progress, record.progress)) {
            deps.store.getState().dispatch(id, { type: "verdict", verdict });
          }
          if (options.readParameters && now - lastReread >= REREAD_INTERVAL_MS) reread();
          return;
        }
        deps.store.getState().dispatch(id, { type: "verdict", verdict });
        finish();
      };

      const unsubscribe = deps.subscribeStatus(evaluate);
      const timer = setInterval(evaluate, WATCH_TICK_MS);
      if (!late && options.readParameters) reread();
      evaluate();
    });
  }

  async function recover(id: string, recovery: NonNullable<RunOptions["recovery"]>, deadline: number) {
    const dispatch = deps.store.getState().dispatch;
    while (deps.now() < deadline && getRecord(id)?.watchUntil === deadline) {
      await new Promise((resolve) => setTimeout(resolve, Math.min(2000, deadline - deps.now())));
      if (deps.now() >= deadline || getRecord(id)?.watchUntil !== deadline) break;
      let timer: ReturnType<typeof setTimeout> | undefined;
      try {
        const reply = await Promise.race([
          recovery.lookup(),
          new Promise<null>((resolve) => { timer = setTimeout(() => resolve(null), deadline - deps.now()); }),
        ]);
        if (!reply || deps.now() > deadline) continue;
        if ("result" in reply) {
          dispatch(id, { type: "late-verified", result: reply.result });
        } else {
          dispatch(id, { type: "late-failed", error: {
            message: reply.error, code: reply.code, plain: null, status: null, transport: deps.transport(),
          } });
        }
        return;
      } catch {
        // A lost lookup or a request still in transit says nothing about the exposure.
      } finally {
        clearTimeout(timer);
      }
    }
    dispatch(id, { type: "watch-ended" });
  }

  function run(actionId: string, options: RunOptions = {}): RunHandle {
    const def = deps.registry.hardware(actionId);
    if (!def) throw new Error(`runAction: "${actionId}" is not a hardware action.`);
    if (def.transport === "composite") throw new Error(`runAction: "${actionId}" fans out; use stopMotion().`);

    const payload = { ...(options.payload ?? {}) };
    const begun = deps.store.getState().begin({ ...commandInput(def, payload, options.subject), confirmed: options.confirmed });
    if (!begun.ok) return begun;
    const { id } = begun;

    const baselineSnapshot = deps.status();
    const baseline = baselineSnapshot?.fresh ? baselineSnapshot.state : null;
    const exposure = options.exposureSeconds
      ?? (typeof payload.exposure === "number" && Number.isFinite(payload.exposure) ? payload.exposure : null);

    // A capture's HTTP call stays open until the bundle commits: its honest
    // progress ("Exposing · est. 42 of 120 s") comes from status meanwhile.
    let stopProgress: (() => void) | null = null;
    if (def.id === "camera.capture") {
      const publish = () => {
        const record = getRecord(id);
        if (!record || record.state !== "requested") return;
        const snapshot = deps.status();
        const progress = captureProgress(snapshot?.fresh ? snapshot.state : null, exposure);
        if (progress && !sameProgress(progress, record.progress)) {
          deps.store.getState().dispatch(id, { type: "progress", progress });
        }
      };
      stopProgress = deps.subscribeStatus(publish);
    }

    const done = (async (): Promise<CommandRecord> => {
      const outcome = await sendOnce(def, payload, options);
      stopProgress?.();
      const classification: Classification = classify(outcome, { action: def.id });
      deps.store.getState().dispatch(id, { type: "outcome", classification, recoveryMs: options.recovery?.windowMs });

      if (classification.state === "rejected" && classification.error.code === "camera_reconnect_required") {
        const snapshot = deps.status();
        deps.onReconnectRequired?.(snapshot?.state.camera?.connection_id ?? null, deps.now(), classification.error.message);
      }

      const record = getRecord(id);
      if (record?.state === "accepted") {
        deps.refetch();
        await watch(id, def, payload, options, baseline, record.respondedAt ?? deps.now(), false);
      } else if (record?.state === "indeterminate" && record.watchUntil !== null) {
        deps.refetch();
        if (options.recovery) await recover(id, options.recovery, record.watchUntil);
        else await watch(id, def, payload, options, baseline, record.respondedAt ?? deps.now(), true);
      }
      return getRecord(id) ?? record!;
    })();

    return { ok: true, id, done };
  }

  function stopMotion(targets: StopTargets): StopHandle[] {
    const actions: StopHandle["action"][] = [];
    if (targets.mount) actions.push("mount.abort");
    if (targets.focuser) actions.push("focuser.abort");
    if (targets.autofocus) actions.push("focus.abort");
    // The user's Stop also ends every motion-class record still in flight.
    deps.store.getState().abortActive((record) =>
      record.target.startsWith("mount") || record.target === "focuser" || record.target === "focus");
    return actions.map((action) => ({ action, handle: run(action) }));
  }

  return { run, stopMotion };
}

// ── The app's runner ─────────────────────────────────────────────────────

function statusSnapshot(): StatusSnapshot | null {
  const state = useStatusStore.getState();
  if (state.data) return { state: state.data, fresh: true, receivedAt: state.fetchedAt };
  if (state.lastGood) return { state: state.lastGood, fresh: false, receivedAt: state.fetchedAt };
  return null;
}

async function sendDirect(def: HardwareActionDef, payload: Record<string, unknown>): Promise<unknown> {
  switch (def.path) {
    case "focus/abort":
      await achernarApi.abortFocusRun();
      return {};
    case "focus/run":
      return achernarApi.startFocusRun(payload);
    default:
      throw new NotSentError(`No direct route is wired for ${def.id}.`);
  }
}

/** Subscribers to `noteReconnectRequired` (lib/commands/reconnect.ts registers itself). */
const reconnectListeners = new Set<NonNullable<RunnerDeps["onReconnectRequired"]>>();

export function onReconnectRequired(listener: NonNullable<RunnerDeps["onReconnectRequired"]>): () => void {
  reconnectListeners.add(listener);
  return () => reconnectListeners.delete(listener);
}

export const runner: Runner = createRunner({
  store: commandStore,
  registry: actionRegistry,
  transport: currentCommandTransport,
  send: (action, payload) => achernarApi.command(action, payload),
  sendDirect,
  status: statusSnapshot,
  subscribeStatus: (listener) => useStatusStore.subscribe(listener),
  refetch: () => { void refetchStatus(); },
  now: () => Date.now(),
  onReconnectRequired: (connectionId, at, message) => {
    for (const listener of reconnectListeners) listener(connectionId, at, message);
  },
});

/** Run one hardware action through the lifecycle. */
export function runAction(actionId: string, options?: RunOptions): RunHandle {
  return runner.run(actionId, options);
}

/** The header Stop and `Ctrl/Cmd+.`. */
export function stopMotion(targets: StopTargets): StopHandle[] {
  return runner.stopMotion(targets);
}
