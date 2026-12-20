/*
 * Command lifecycle (redesign plan 4.5).
 *
 *   idle ──► requested ──┬─► rejected
 *                        ├─► not sent
 *                        ├─► indeterminate ──(effect seen within 120 s)──► verified · late
 *                        └─► accepted ──┬─► in progress ──┬─► verified
 *                                       │                 ├─► applied differently
 *                                       │                 ├─► not verifiable
 *                                       │                 └─► verify timeout
 *                                       └─► (the same terminal states directly)
 *   any non-terminal state ──(user Stop/Abort)──► aborted
 *
 * `reduce` is pure: every event carries its own time, so nothing here reads a
 * clock. Illegal events are IGNORED, not thrown: they are races, not bugs
 * (a reply that lands after the operator pressed Stop, a verdict for a record
 * that already timed out), and throwing from a store update would take the
 * Stop button down with it. `reduce` returns the same object for an ignored
 * event, so callers and tests can tell with `===`.
 *
 * Two placements the diagram leaves open, decided here:
 * - Indeterminate is terminal. It is an outcome ("may have run"); the record
 *   keeps `watchUntil` while late verification is open. A correlated result
 *   may confirm success or report failure. Sending the same action and target again
 *   within RESEND_CONFIRM_WINDOW_MS needs `confirmed: true` from an explicit
 *   operator choice: a relative focuser move retried after a relay 202 would
 *   otherwise move twice. Abort-class actions are exempt (rule 3).
 * - Progress while still Requested annotates the record without changing its
 *   state. A capture's HTTP call stays open until the bundle commits, so its
 *   honest "Exposing · est. 42 of 120 s" arrives before the response does.
 */

import { createStore, type StoreApi } from "zustand/vanilla";
import { useStore } from "zustand";
import { formatAge } from "../format";
import type { StatusLevel } from "../status/vocabulary";
import type { Classification, CommandError, IndeterminateReason, NotSentReason } from "./classify";
import { LATE_WINDOW_MS, NO_READBACK, type Progress, type Verdict } from "./verify";

export const LIFECYCLE_STATES = [
  "idle",
  "requested",
  "accepted",
  "in-progress",
  "verified",
  "verified-late",
  "applied-differently",
  "not-verifiable",
  "verify-timeout",
  "rejected",
  "not-sent",
  "indeterminate",
  "aborted",
] as const;
export type LifecycleState = (typeof LIFECYCLE_STATES)[number];

const NON_TERMINAL: ReadonlySet<LifecycleState> = new Set(["idle", "requested", "accepted", "in-progress"]);

export function isTerminal(state: LifecycleState): boolean {
  return !NON_TERMINAL.has(state);
}

export type LifecycleEvent =
  | { type: "request"; at: number }
  | { type: "outcome"; at: number; classification: Classification; recoveryMs?: number }
  | { type: "progress"; at: number; progress: Progress }
  | { type: "verdict"; at: number; verdict: Verdict }
  | { type: "late-verified"; at: number; label?: string; result?: Record<string, unknown> }
  | { type: "late-failed"; at: number; error: CommandError }
  | { type: "watch-ended"; at: number }
  | { type: "abort"; at: number };

export interface CommandRecord {
  id: string;
  action: string;
  /** What the action addresses: "camera", "mount", "camera:iso". Duplicates are per action and target. */
  target: string;
  payload: Readonly<Record<string, unknown>>;
  /** What the control names, for "Requested ISO 800…". */
  subject: string | null;
  abortClass: boolean;
  /** Has an effect `/status` can show, so Indeterminate is watched for 120 s. */
  lateVerifiable: boolean;
  state: LifecycleState;
  createdAt: number;
  requestedAt: number | null;
  /** When the outcome (accepted, rejected, not sent, indeterminate) arrived. */
  respondedAt: number | null;
  /** When the record entered its (latest) terminal state. */
  settledAt: number | null;
  /** Indeterminate only: late verification is open until this time; null once closed. */
  watchUntil: number | null;
  /** The accepted response payload. */
  result: Readonly<Record<string, unknown>> | null;
  error: CommandError | null;
  notSent: NotSentReason | null;
  indeterminate: IndeterminateReason | null;
  progress: Progress | null;
  /** The terminal verdict's words ("Applied 30 s (asked 45 s)"). */
  verdict: Extract<Verdict, { label: string }> | null;
  history: ReadonlyArray<{ state: LifecycleState; at: number }>;
}

export interface NewRecord {
  id: string;
  action: string;
  target: string;
  payload?: Readonly<Record<string, unknown>>;
  subject?: string | null;
  abortClass?: boolean;
  lateVerifiable?: boolean;
  at: number;
}

export function createRecord(input: NewRecord): CommandRecord {
  return {
    id: input.id,
    action: input.action,
    target: input.target,
    payload: input.payload ?? {},
    subject: input.subject ?? null,
    abortClass: input.abortClass ?? false,
    lateVerifiable: input.lateVerifiable ?? false,
    state: "idle",
    createdAt: input.at,
    requestedAt: null,
    respondedAt: null,
    settledAt: null,
    watchUntil: null,
    result: null,
    error: null,
    notSent: null,
    indeterminate: null,
    progress: null,
    verdict: null,
    history: [{ state: "idle", at: input.at }],
  };
}

function enter(record: CommandRecord, state: LifecycleState, at: number, patch: Partial<CommandRecord> = {}): CommandRecord {
  return {
    ...record,
    ...patch,
    state,
    settledAt: isTerminal(state) ? at : record.settledAt,
    history: [...record.history, { state, at }],
  };
}

const VERDICT_STATE: Readonly<Record<Exclude<Verdict["kind"], "pending">, LifecycleState>> = {
  verified: "verified",
  "applied-differently": "applied-differently",
  "not-verifiable": "not-verifiable",
  timeout: "verify-timeout",
};

/** The transition function. Returns `record` itself when the event is illegal in its state. */
export function reduce(record: CommandRecord, event: LifecycleEvent): CommandRecord {
  const { state } = record;
  switch (event.type) {
    case "request":
      return state === "idle" ? enter(record, "requested", event.at, { requestedAt: event.at }) : record;

    case "outcome": {
      if (state !== "requested") return record;
      const c = event.classification;
      const at = event.at;
      switch (c.state) {
        case "accepted":
          return enter(record, "accepted", at, { respondedAt: at, result: c.payload });
        case "rejected":
          return enter(record, "rejected", at, { respondedAt: at, error: c.error, progress: null });
        case "not-sent":
          return enter(record, "not-sent", at, { respondedAt: at, error: c.error, notSent: c.reason, progress: null });
        case "indeterminate":
          return enter(record, "indeterminate", at, {
            respondedAt: at,
            error: c.error,
            indeterminate: c.reason,
            progress: null,
            watchUntil: event.recoveryMs ? at + event.recoveryMs : record.lateVerifiable ? at + LATE_WINDOW_MS : null,
          });
      }
      return record;
    }

    case "progress":
      if (state === "requested") return { ...record, progress: event.progress };
      if (state === "in-progress") return { ...record, progress: event.progress };
      if (state === "accepted") return enter(record, "in-progress", event.at, { progress: event.progress });
      return record;

    case "verdict": {
      if (state !== "accepted" && state !== "in-progress") return record;
      const v = event.verdict;
      if (v.kind === "pending") {
        if (!v.progress) return record;
        return state === "accepted"
          ? enter(record, "in-progress", event.at, { progress: v.progress })
          : { ...record, progress: v.progress };
      }
      return enter(record, VERDICT_STATE[v.kind], event.at, { verdict: v, progress: null });
    }

    case "late-failed":
      if (state !== "indeterminate" || record.watchUntil === null || event.at > record.watchUntil) return record;
      return enter(record, "rejected", event.at, { watchUntil: null, error: event.error });
    case "late-verified":
      if (state !== "indeterminate" || record.watchUntil === null || event.at > record.watchUntil) return record;
      return enter(record, "verified-late", event.at, {
        watchUntil: null,
        result: event.result ?? record.result,
        error: null,
        indeterminate: null,
        verdict: { kind: "verified", label: event.label ?? "Verified · late" },
      });

    case "watch-ended":
      return state === "indeterminate" && record.watchUntil !== null ? { ...record, watchUntil: null } : record;

    case "abort":
      return isTerminal(state) ? record : enter(record, "aborted", event.at, { progress: null });
  }
}

/** Whether `event` would change `record` (for disabling controls, and for tests). */
export function canApply(record: CommandRecord, event: LifecycleEvent): boolean {
  return reduce(record, event) !== record;
}

// ── Severity and words ───────────────────────────────────────────────────

/** Each state's severity (plan 4.2, 4.5). Not sent is Unsupported when the action does not exist on this path. */
export function levelOf(record: Pick<CommandRecord, "state" | "notSent">): StatusLevel {
  switch (record.state) {
    case "idle":
      return "off";
    case "requested":
    case "accepted":
    case "in-progress":
      return "active";
    case "verified":
    case "verified-late":
      return "normal";
    case "not-verifiable":
      return "standby";
    case "applied-differently":
    case "verify-timeout":
    case "indeterminate":
    case "aborted":
      return "caution";
    case "rejected":
      return "serious";
    case "not-sent":
      return record.notSent === "unsupported-action" || record.notSent === "relay-disallowed" ? "unsupported" : "serious";
  }
}

export interface CommandDisplay {
  level: StatusLevel;
  /** The chip label, in the plan's words. */
  label: string;
  /** The plain-language line (rule 6), when there is one. */
  plain: string | null;
  /** The verbatim daemon or relay text, when the label does not already show it. */
  detail: string | null;
}

/** Lowercases the first letter of an action label: "Start live view" → "start live view". */
function asObject(label: string): string {
  return label.length > 1 && label[1] === label[1].toLowerCase() ? label[0].toLowerCase() + label.slice(1) : label;
}

function indeterminateLabel(record: CommandRecord, now: number | undefined): string {
  const waited = record.requestedAt !== null && record.respondedAt !== null ? record.respondedAt - record.requestedAt : null;
  const within = waited !== null ? `No result within ${formatAge(waited)}.` : "No result.";
  const watching = record.watchUntil !== null && (now === undefined || now <= record.watchUntil);
  if (watching && record.action === "camera.capture") return "Checking for a saved capture. Sending again may take another exposure.";
  const next = watching ? "Watching device state." : "Check the device state.";
  switch (record.indeterminate) {
    case "relay-pending":
      return `${within} The relay cannot report it later; ${watching ? "watching device state." : "check the device state."}`;
    case "relay-lost-reply":
      return `The relay lost the reply; the command may still be running. ${next}`;
    case "outcome-unknown":
      return `The daemon cannot tell whether it ran. ${next}`;
    case "network":
      return `No reply; the request may have reached the daemon. ${next}`;
    case "timeout":
      return `${within} ${next}`;
    default:
      return `No readable reply; the command may have run. ${next}`;
  }
}

/**
 * The chip for a record. `actionLabel` comes from the registry ("Start live
 * view"); `now` decides whether an Indeterminate record is still watched.
 */
export function describe(record: CommandRecord, options: { actionLabel?: string; now?: number } = {}): CommandDisplay {
  const level = levelOf(record);
  const subject = record.subject ?? (options.actionLabel ? asObject(options.actionLabel) : record.action);
  const error = record.error;
  const none = { plain: null, detail: null };

  switch (record.state) {
    case "idle":
      return { level, label: "Not sent yet", ...none };
    case "requested":
      return { level, label: record.progress?.label ?? `Requested ${subject}…`, ...none };
    case "accepted":
      return { level, label: "Accepted", ...none };
    case "in-progress":
      return { level, label: record.progress?.label ?? "In progress", ...none };
    case "verified":
      return { level, label: record.verdict?.label ?? "Verified", plain: null, detail: record.verdict?.detail ?? null };
    case "verified-late":
      return { level, label: "Verified · late", plain: null, detail: record.verdict?.label !== "Verified · late" ? record.verdict?.label ?? null : null };
    case "applied-differently":
    case "verify-timeout":
      return { level, label: record.verdict?.label ?? "Accepted, not confirmed", plain: null, detail: record.verdict?.detail ?? null };
    case "not-verifiable":
      return { level, label: NO_READBACK, plain: null, detail: record.verdict?.detail ?? null };
    case "rejected": {
      if (record.indeterminate) return { level, label: "Failed", plain: error?.plain ?? null, detail: error?.message ?? null };
      // "Rejected: camera_busy" (plan 4.2), the code verbatim; the message below it.
      if (error?.code) return { level, label: `Rejected: ${error.code}`, plain: error.plain, detail: error.message };
      return { level, label: `Rejected: ${error?.message ?? "the daemon refused"}`, plain: error?.plain ?? null, detail: null };
    }
    case "not-sent":
      return { level, label: `Not sent: ${error?.message ?? "no transport"}`, plain: null, detail: null };
    case "indeterminate":
      return { level, label: indeterminateLabel(record, options.now), plain: error?.plain ?? null, detail: error?.message ?? null };
    case "aborted":
      return { level, label: "Aborted", ...none };
  }
}

// ── Store ────────────────────────────────────────────────────────────────

/** One Activity log line (rule 7): appended whenever a record enters a terminal state. */
export interface ActivityEntry {
  recordId: string;
  action: string;
  target: string;
  payload: Readonly<Record<string, unknown>>;
  state: LifecycleState;
  level: StatusLevel;
  label: string;
  requestedAt: number | null;
  respondedAt: number | null;
  at: number;
  result: Readonly<Record<string, unknown>> | null;
  error: CommandError | null;
}

export interface BeginInput {
  action: string;
  target: string;
  payload?: Readonly<Record<string, unknown>>;
  subject?: string | null;
  abortClass?: boolean;
  lateVerifiable?: boolean;
  /** The operator chose to send again after an Indeterminate outcome (see RESEND_CONFIRM_WINDOW_MS). */
  confirmed?: boolean;
}

/** How long after an Indeterminate outcome a repeat needs the operator's confirmation. */
export const RESEND_CONFIRM_WINDOW_MS = LATE_WINDOW_MS;

export type BeginResult =
  | { ok: true; id: string }
  | { ok: false; reason: "duplicate"; blockingId: string }
  /** The last identical request may still have run; ask before sending again. */
  | { ok: false; reason: "confirm-after-indeterminate"; blockingId: string };

export interface CommandStoreState {
  records: Readonly<Record<string, CommandRecord>>;
  /** Record ids, oldest first. */
  order: readonly string[];
  activity: readonly ActivityEntry[];
  /** Creates a record and moves it to Requested, unless a duplicate is in flight (rule 2). */
  begin(input: BeginInput): BeginResult;
  /** Applies one event at the store's clock. */
  dispatch(id: string, event: DistributiveOmit<LifecycleEvent, "at">): void;
  /** The non-terminal record for this action and target, if any. */
  inFlight(action: string, target: string): CommandRecord | null;
  /** An Indeterminate record for this action and target settled within RESEND_CONFIRM_WINDOW_MS, if any. */
  recentIndeterminate(action: string, target: string): CommandRecord | null;
  /** The user's Stop: aborts every non-terminal, non-abort-class record that matches. Returns their ids. */
  abortActive(match?: (record: CommandRecord) => boolean): string[];
}

type DistributiveOmit<T, K extends PropertyKey> = T extends unknown ? Omit<T, K> : never;

export interface CommandStoreOptions {
  now?: () => number;
  newId?: () => string;
  /** Terminal records kept in `records` (watched Indeterminate ones are never pruned). */
  maxRecords?: number;
  /** Activity log length. */
  maxActivity?: number;
}

function activityFor(record: CommandRecord, at: number): ActivityEntry {
  const shown = describe(record, { now: at });
  return {
    recordId: record.id,
    action: record.action,
    target: record.target,
    payload: record.payload,
    state: record.state,
    level: shown.level,
    label: shown.label,
    requestedAt: record.requestedAt,
    respondedAt: record.respondedAt,
    at,
    result: record.result,
    error: record.error,
  };
}

export function createCommandStore(options: CommandStoreOptions = {}): StoreApi<CommandStoreState> {
  const now = options.now ?? (() => Date.now());
  let counter = 0;
  const newId = options.newId ?? (() => `cmd-${++counter}`);
  const maxRecords = options.maxRecords ?? 200;
  const maxActivity = options.maxActivity ?? 500;

  return createStore<CommandStoreState>()((set, get) => {
    /** Applies events to records, logs terminal entries, prunes, all in one `set`. */
    const commit = (updates: Array<{ id: string; event: LifecycleEvent }>) => {
      const { records, order, activity } = get();
      let nextRecords: Record<string, CommandRecord> | null = null;
      const logged: ActivityEntry[] = [];
      for (const { id, event } of updates) {
        const current = (nextRecords ?? records)[id];
        if (!current) continue;
        const next = reduce(current, event);
        if (next === current) continue;
        nextRecords ??= { ...records };
        nextRecords[id] = next;
        if (next.state !== current.state && isTerminal(next.state)) logged.push(activityFor(next, event.at));
      }
      if (!nextRecords) return;
      const nextActivity = logged.length ? [...activity, ...logged].slice(-maxActivity) : activity;
      set({ ...prune(nextRecords, order, maxRecords), activity: nextActivity });
    };

    return {
      records: {},
      order: [],
      activity: [],

      begin(input) {
        if (!input.abortClass) {
          const blocking = get().inFlight(input.action, input.target);
          if (blocking) return { ok: false, reason: "duplicate", blockingId: blocking.id };
          const uncertain = input.confirmed ? null : get().recentIndeterminate(input.action, input.target);
          if (uncertain) return { ok: false, reason: "confirm-after-indeterminate", blockingId: uncertain.id };
        }
        const at = now();
        const id = newId();
        const record = reduce(createRecord({ ...input, id, at }), { type: "request", at });
        const { records, order } = get();
        set(prune({ ...records, [id]: record }, [...order, id], maxRecords));
        return { ok: true, id };
      },

      dispatch(id, event) {
        commit([{ id, event: { ...event, at: now() } as LifecycleEvent }]);
      },

      inFlight(action, target) {
        const { records, order } = get();
        for (let i = order.length - 1; i >= 0; i--) {
          const record = records[order[i]];
          if (record && record.action === action && record.target === target && !isTerminal(record.state)) return record;
        }
        return null;
      },

      recentIndeterminate(action, target) {
        const { records, order } = get();
        const at = now();
        for (let i = order.length - 1; i >= 0; i--) {
          const record = records[order[i]];
          if (!record || record.action !== action || record.target !== target) continue;
          // Only the newest record for this action and target speaks for it.
          return record.state === "indeterminate" && record.settledAt !== null && (at <= (record.watchUntil ?? -1) || at - record.settledAt <= RESEND_CONFIRM_WINDOW_MS)
            ? record
            : null;
        }
        return null;
      },

      abortActive(match = () => true) {
        const { records, order } = get();
        const at = now();
        const ids = order.filter((id) => {
          const record = records[id];
          return record && !record.abortClass && !isTerminal(record.state) && match(record);
        });
        commit(ids.map((id) => ({ id, event: { type: "abort", at } })));
        return ids;
      },
    };
  });
}

/** Drops the oldest terminal, unwatched records beyond `max`. */
function prune(
  records: Record<string, CommandRecord>,
  order: readonly string[],
  max: number,
): { records: Record<string, CommandRecord>; order: readonly string[] } {
  if (order.length <= max) return { records, order };
  let excess = order.length - max;
  const dropped = new Set<string>();
  for (const id of order) {
    if (excess === 0) break;
    const record = records[id];
    if (record && isTerminal(record.state) && record.watchUntil === null) {
      dropped.add(id);
      excess--;
    }
  }
  if (dropped.size === 0) return { records, order };
  const kept: Record<string, CommandRecord> = {};
  for (const id of order) if (!dropped.has(id)) kept[id] = records[id];
  return { records: kept, order: order.filter((id) => !dropped.has(id)) };
}

/** The app's one command store. */
export const commandStore = createCommandStore();

/** React binding for `commandStore`. */
export function useCommandStore<T>(selector: (state: CommandStoreState) => T): T {
  return useStore(commandStore, selector);
}
