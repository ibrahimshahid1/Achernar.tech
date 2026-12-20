/*
 * Command response classification (redesign plan 4.5, rule 5).
 *
 * One outcome in, one lifecycle state out, decided by transport, HTTP status
 * and message, never by `ok:false` alone. Django's local fallback ignores the
 * client's wait and times out after 5 s, so a relay failure often means "still
 * running", not "refused" (plan section 0, row 24).
 *
 * The relay's message strings are matched exactly. They were read from
 * `backend/apps/equipment/views.py` (`send_relay_command`, `command`,
 * `_local_command_fallback`) and the daemon's tunnel strings from
 * `achernar-daemon/src/relay_commands.rs` and `api/equipment.rs`
 * (`relay_error`: "code: message"). Backend ask 4 replaces the string matching
 * with machine-readable codes.
 *
 * Callers do not change in M3. The builders at the bottom turn what a caller
 * of `api/achernar.ts` actually holds (a returned `RelayCommandResult`, or a
 * thrown `HttpError`, `TypeError`, `DOMException` or plain `Error`) into the
 * normalised input.
 */

import type { RelayCommandResult } from "../../types/achernar";
import {
  bareStatusText,
  isOutcomeUnknownCode,
  kindOfAction,
  plainLanguageFor,
  type DeviceKind,
} from "./daemonErrors";

export type Transport = "direct" | "relay";

/** Why a command never reached a daemon that could run it. */
export type NotSentReason =
  | "no-daemon" // nothing behind the relay
  | "relay-unconfigured" // Django has no Channels layer
  | "unsupported-action" // the daemon does not publish the action
  | "relay-disallowed" // published for the direct API only (D12: jog, pulse guide)
  | "validation" // the client or Django refused the arguments before sending
  | "unreachable"; // the request could not leave this page

/** Why the outcome is unknown. Each may have run on the hardware. */
export type IndeterminateReason =
  | "relay-pending" // relay 202: the wait ended before the daemon answered
  | "relay-lost-reply" // Django's local fallback was refused or timed out
  | "outcome-unknown" // the daemon itself cannot tell (`*_outcome_unknown`, or a fallback 504)
  | "network" // the connection failed after the request left
  | "timeout" // the browser gave up waiting
  | "unreadable-reply"; // a reply arrived that no layer of this stack writes

/** A failed command's error, ready to render (rule 6). */
export interface CommandError {
  /** The daemon's machine code, verbatim. Null when there is none. */
  code: string | null;
  /** The daemon's or the relay's own text, verbatim; our sentence only when neither sent one. */
  message: string;
  /** The plain-language line under the code or status. */
  plain: string | null;
  /** The HTTP status, when a response arrived. */
  status: number | null;
  transport: Transport | null;
}

export type Classification =
  | { state: "accepted"; payload: Record<string, unknown> | null }
  | { state: "rejected"; error: CommandError }
  | { state: "not-sent"; reason: NotSentReason; error: CommandError }
  | { state: "indeterminate"; reason: IndeterminateReason; error: CommandError };

/** The normalised outcome of one send. */
export type CommandOutcome =
  /** An HTTP response. `body` is parsed JSON, the raw text when it did not parse, or null. */
  | { kind: "response"; transport: Transport; status: number; body: unknown }
  /** `fetch` rejected (connection refused, reset, DNS, CORS). `sent` is false only when the request provably never left. */
  | { kind: "network-error"; transport: Transport; sent: boolean; message?: string }
  /** The browser stopped waiting (an AbortSignal timeout). */
  | { kind: "timeout"; transport: Transport; sent: boolean; afterMs?: number }
  /** A 2xx whose body could not be parsed: the command ran or not, we cannot read which. */
  | { kind: "unreadable-response"; transport: Transport; message?: string }
  /** Refused on this side before any request: argument validation, an unpublished action. */
  | { kind: "not-sent"; reason: NotSentReason; message: string };

export interface ClassifyOptions {
  /** The action sent; names the device in bare-status messages. */
  action?: string;
  /** The device the bare-status messages name ("Mount not connected"); defaults to the action's namespace. */
  kind?: DeviceKind | null;
}

// ── Message strings, matched exactly ─────────────────────────────────────

/** Django's relay strings (`backend/apps/equipment/views.py`). */
export const RELAY_MESSAGES = {
  /** 503 from `send_relay_command`: no live tunnel. Not sent. */
  noConnectedDaemon: "No connected daemon is available for relay commands.",
  /** 503 from `command`: no tunnel and no localhost daemon. Not sent. */
  noDaemonReachable: "No daemon is reachable, by relay or on localhost.",
  /** 503 from `send_relay_command`. Not sent. */
  channelsNotConfigured: "Django Channels layer is not configured.",
  /** 400 from `command`; the action name follows (the fixed part is matched exactly). Not sent. */
  unsupportedActionPrefix: "Unsupported action: ",
  /** 400 `detail` from `command` when the body has no action. Not sent. */
  actionRequired: "action is required.",
  /** 503 from `_local_command_fallback`: refused *or timed out*; the fallback cannot tell. Indeterminate. */
  localDaemonUnreachable: "Local daemon is not reachable from Django.",
} as const;

/** The daemon's tunnel strings for commands it refuses before running anything (`relay_commands.rs`). */
export const DAEMON_RELAY_MESSAGES = {
  /** `{action} is not available over the relay; use the direct daemon API` (D12). */
  directOnlySuffix: " is not available over the relay; use the direct daemon API",
  /** `Unsupported relay action: {action}. See GET /api/v1/commands for the N this daemon handles.` */
  unsupportedRelayActionPrefix: "Unsupported relay action: ",
} as const;

/** What `api/achernar.ts` throws on this side of the wire. */
export const CLIENT_MESSAGES = {
  /** `send()` when the daemon's registry lacks the action. */
  unpublishedPrefix: "The daemon does not publish \"",
  /** `sendFor()` turning a relay 202 into a throw. */
  stillRunningSuffix: " is still running on the daemon.",
} as const;

/** `requireNumber` and friends: "mount.sync requires a numeric \"ra\" (got …)". */
const CLIENT_VALIDATION = /^[a-z][a-z_]*\.[a-z_]+ requires /;

/** The `code: message` prefix the daemon puts on equipment-layer relay errors. */
const RELAY_CODE_PREFIX = /^([a-z][a-z0-9]*(?:_[a-z0-9]+)+): /;

/** The suffix for a fallback error that carries only a reason phrase (plan 4.5 table). */
export const REASON_PHRASE_SUFFIX = "(the relay did not forward the daemon's reason)";

// ── Classification ───────────────────────────────────────────────────────

export function classify(outcome: CommandOutcome, options: ClassifyOptions = {}): Classification {
  switch (outcome.kind) {
    case "response":
      return outcome.transport === "relay"
        ? classifyRelay(outcome.status, outcome.body)
        : classifyDirect(outcome.status, outcome.body, options);
    case "network-error":
      return outcome.sent
        ? indeterminate("network", outcome.message ?? "The connection failed after the request left this page.", outcome.transport)
        : notSent("unreachable", outcome.message ?? "The request could not leave this page.", null, outcome.transport);
    case "timeout":
      return outcome.sent
        ? indeterminate("timeout", "This page stopped waiting before a reply arrived.", outcome.transport)
        : notSent("unreachable", "The request timed out before it was sent.", null, outcome.transport);
    case "unreadable-response":
      return indeterminate("unreadable-reply", outcome.message ?? "The reply could not be read.", outcome.transport);
    case "not-sent":
      return notSent(outcome.reason, outcome.message, null, null);
  }
}

function classifyDirect(status: number, body: unknown, options: ClassifyOptions): Classification {
  if (isSuccess(status)) return { state: "accepted", payload: asRecord(body) };

  const structured = daemonError(body);
  if (structured) {
    const error: CommandError = {
      code: structured.code,
      message: structured.message,
      plain: plainLanguageFor(structured.code),
      status,
      transport: "direct",
    };
    // Rows of the plan's table say Rejected; the daemon's own
    // `*_outcome_unknown` says it cannot tell, so Rejected would be false.
    return isOutcomeUnknownCode(structured.code)
      ? { state: "indeterminate", reason: "outcome-unknown", error }
      : { state: "rejected", error };
  }

  // The daemon never answers a bare 502/503/504: every daemon error is an
  // ApiError body. These come from a proxy (section 6.9 HTTPS profile), which
  // may have forwarded the request before failing.
  if (status === 502 || status === 503 || status === 504) {
    return indeterminate(
      "unreadable-reply",
      `HTTP ${status} from a proxy, not the daemon; the command may have reached it.`,
      "direct",
      status,
    );
  }

  // A bare status: axum rejected the request before a handler ran, or a
  // legacy handler answered with a status only (rule 6, client-side map).
  const kind = options.kind !== undefined ? options.kind : kindOfAction(options.action);
  const text = typeof body === "string" ? body.trim() : "";
  return {
    state: "rejected",
    error: {
      code: null,
      message: text ? truncate(text) : `HTTP ${status}`,
      plain: bareStatusText(status, kind),
      status,
      transport: "direct",
    },
  };
}

function classifyRelay(status: number, body: unknown): Classification {
  const record = asRecord(body);

  if (isSuccess(status)) {
    if (record?.pending === true) {
      return indeterminate("relay-pending", "The relay's wait ended before the daemon reported a result.", "relay", status);
    }
    if (record?.ok === true) return { state: "accepted", payload: asRecord(record.payload) };
    if (record?.ok === false) return rejectedRelayString(relayText(record) ?? "The daemon reported a failure.", status);
    return indeterminate("unreadable-reply", "The relay answered without a command result.", "relay", status);
  }

  const text = record ? relayText(record) : null;

  // Django's own refusals and losses, matched exactly.
  if (text !== null) {
    if (status === 503 && (text === RELAY_MESSAGES.noConnectedDaemon || text === RELAY_MESSAGES.noDaemonReachable)) {
      return notSent("no-daemon", text, status, "relay");
    }
    if (status === 503 && text === RELAY_MESSAGES.channelsNotConfigured) {
      return notSent("relay-unconfigured", text, status, "relay");
    }
    if (status === 400 && text.startsWith(RELAY_MESSAGES.unsupportedActionPrefix)) {
      return notSent("unsupported-action", text, status, "relay");
    }
    if (status === 400 && text === RELAY_MESSAGES.actionRequired) {
      return notSent("validation", text, status, "relay");
    }
    if (status === 503 && text === RELAY_MESSAGES.localDaemonUnreachable) {
      return {
        state: "indeterminate",
        reason: "relay-lost-reply",
        error: { code: null, message: text, plain: null, status, transport: "relay" },
      };
    }
  }

  if (record && record.ok === false && text !== null) {
    if (typeof record.error_code === "string") return rejectedRelayString(text, status, record.error_code);
    // The tunnel stores the daemon's COMMAND_RESULT, which always carries
    // `command_id`, and Django adds `daemon_id`. The local fallback writes
    // neither, and its `error` is urllib's reason phrase.
    if ("daemon_id" in record || "command_id" in record) return rejectedRelayString(text, status);
    return fallbackReasonPhrase(status, text);
  }

  // No Django JSON body: a proxy page or a server crash. A 5xx may have come
  // after Django forwarded the command; a 4xx stopped it before.
  if (status >= 500) {
    return indeterminate(
      "unreadable-reply",
      `HTTP ${status} without a relay result; the command may have reached the daemon.`,
      "relay",
      status,
    );
  }
  return notSent(
    "validation",
    text ?? (typeof body === "string" && body.trim() ? truncate(body.trim()) : `HTTP ${status} from the relay`),
    status,
    "relay",
  );
}

/** A 502 tunnel string: the daemon answered. Shown verbatim (rule 6). */
function rejectedRelayString(text: string, status: number, explicitCode?: string): Classification {
  if (text.endsWith(DAEMON_RELAY_MESSAGES.directOnlySuffix)) {
    return notSent("relay-disallowed", text, status, "relay");
  }
  if (text.startsWith(DAEMON_RELAY_MESSAGES.unsupportedRelayActionPrefix)) {
    return notSent("unsupported-action", text, status, "relay");
  }
  const code = explicitCode ?? RELAY_CODE_PREFIX.exec(text)?.[1] ?? null;
  const error: CommandError = { code, message: text, plain: plainLanguageFor(code), status, transport: "relay" };
  return isOutcomeUnknownCode(code)
    ? { state: "indeterminate", reason: "outcome-unknown", error }
    : { state: "rejected", error };
}

/**
 * The local fallback forwards only urllib's reason phrase ("Conflict"). A 504
 * is the daemon's status for both `*_timeout` and `*_outcome_unknown`, and the
 * phrase cannot say which, so it stays Indeterminate rather than Rejected.
 */
function fallbackReasonPhrase(status: number, phrase: string): Classification {
  const message = `HTTP ${status}${phrase ? ` ${phrase}` : ""} ${REASON_PHRASE_SUFFIX}`;
  const error: CommandError = { code: null, message, plain: null, status, transport: "relay" };
  return status === 504
    ? { state: "indeterminate", reason: "outcome-unknown", error }
    : { state: "rejected", error };
}

/** Relay bodies put the text in `error` (COMMAND_RESULT) or `detail` (DRF-style refusals). */
function relayText(record: Record<string, unknown>): string | null {
  if (typeof record.error === "string") return record.error;
  if (typeof record.detail === "string") return record.detail;
  return null;
}

/** The daemon's `{error: {code, message}}` (`api/api_error.rs`). */
function daemonError(body: unknown): { code: string; message: string } | null {
  const error = asRecord(asRecord(body)?.error);
  if (!error || typeof error.code !== "string") return null;
  return { code: error.code, message: typeof error.message === "string" ? error.message : error.code };
}

function notSent(reason: NotSentReason, message: string, status: number | null, transport: Transport | null): Classification {
  return { state: "not-sent", reason, error: { code: null, message, plain: null, status, transport } };
}

function indeterminate(reason: IndeterminateReason, message: string, transport: Transport, status: number | null = null): Classification {
  return { state: "indeterminate", reason, error: { code: null, message, plain: null, status, transport } };
}

function isSuccess(status: number): boolean {
  return status >= 200 && status < 300;
}

function asRecord(value: unknown): Record<string, unknown> | null {
  return value !== null && typeof value === "object" && !Array.isArray(value) ? (value as Record<string, unknown>) : null;
}

function truncate(text: string, max = 300): string {
  return text.length > max ? `${text.slice(0, max - 1)}…` : text;
}

// ── Builders from what a caller of api/achernar.ts holds ─────────────────

/**
 * A value `achernarApi.command()` (`send`) returned. The relay's status is not
 * kept by `httpJson`, so it is restored from the body: `pending` is the 202,
 * anything else that resolved is the 200. On the direct transport `send`
 * wraps the daemon's own 2xx body as `{ok: true, payload}`.
 */
export function outcomeFromResult(result: RelayCommandResult, transport: Transport): CommandOutcome {
  if (transport === "direct") return { kind: "response", transport, status: 200, body: result.payload ?? {} };
  return { kind: "response", transport, status: result.pending ? 202 : 200, body: result };
}

export interface ThrownContext {
  transport: Transport;
  /**
   * Whether the request may have left this page. Defaults to true: on the
   * direct transport `send()` first fetches the daemon's command registry,
   * and a TypeError from that fetch looks the same from outside. Assuming
   * "sent" turns that case into Indeterminate, which is the safe error.
   */
  sent?: boolean;
}

/**
 * What `send`/`sendFor`/`httpJson` threw. `HttpError` is recognised by shape
 * (a numeric `status`, optional `bodyText`), so this module does not import
 * the transport.
 */
export function outcomeFromThrown(error: unknown, context: ThrownContext): CommandOutcome {
  const { transport } = context;
  const sent = context.sent ?? true;

  if (isHttpErrorLike(error)) {
    return { kind: "response", transport, status: error.status, body: parseBody(error.bodyText) };
  }

  const name = error instanceof Error || isDomExceptionLike(error) ? (error as { name: string }).name : "";
  const message = error instanceof Error ? error.message : typeof error === "string" ? error : "";

  if (name === "TimeoutError" || name === "AbortError") return { kind: "timeout", transport, sent };
  // fetch() rejects with a TypeError for network failures ("Failed to fetch",
  // "Load failed", "NetworkError when attempting to fetch resource.").
  if (error instanceof TypeError) return { kind: "network-error", transport, sent, message };
  // httpJson's JSON.parse on a 2xx body.
  if (error instanceof SyntaxError) return { kind: "unreadable-response", transport, message };

  if (message.startsWith(CLIENT_MESSAGES.unpublishedPrefix)) {
    return { kind: "not-sent", reason: "unsupported-action", message };
  }
  if (message.endsWith(CLIENT_MESSAGES.stillRunningSuffix)) {
    // sendFor() turned a relay 202 into a throw; restore the 202.
    return { kind: "response", transport: "relay", status: 202, body: { ok: null, pending: true } };
  }
  if (CLIENT_VALIDATION.test(message)) return { kind: "not-sent", reason: "validation", message };

  // Anything else: unknown provenance. Unsent is provable only by the caller.
  return sent
    ? { kind: "network-error", transport, sent: true, message: message || "The command failed without a reply." }
    : { kind: "not-sent", reason: "validation", message: message || "The command was refused before sending." };
}

function isHttpErrorLike(error: unknown): error is { status: number; bodyText?: string } {
  return error instanceof Error && typeof (error as { status?: unknown }).status === "number";
}

function isDomExceptionLike(error: unknown): boolean {
  return typeof DOMException !== "undefined" && error instanceof DOMException;
}

function parseBody(text: string | undefined): unknown {
  if (text === undefined) return null;
  const trimmed = text.trim();
  if (!trimmed) return null;
  try {
    return JSON.parse(trimmed);
  } catch {
    return trimmed;
  }
}
