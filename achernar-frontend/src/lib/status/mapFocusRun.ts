/*
 * Autofocus run state (redesign plan 4.3, focus run row; 6.1.9; S14).
 *
 * The daemon sends `FocusRunState` as its Debug string ("Sweeping"), from
 * `GET /focus/status`, `GET /focus/history` and the `POST /focus/run`
 * response (daemon `focus/focus_agent.rs`, `api/focus.rs`). The client's
 * `useFocusRun` invents lower-case "idle" / "running" / "converged" /
 * "failed"; both spellings are accepted.
 *
 * In the daemon, `Moving` is entered before each sweep position (the final
 * move to best focus happens after the agent returns), and nothing enters
 * `Settling` today.
 */

import { formatClock, isDisplayable } from "@/lib/format";
import { withReason, type StatusView } from "./statusView";

export const DAEMON_FOCUS_RUN_STATES = [
  "Idle",
  "Initializing",
  "Sweeping",
  "Measuring",
  "Evaluating",
  "Moving",
  "Settling",
  "Converged",
  "Failed",
  "Aborted",
] as const;
export type DaemonFocusRunState = (typeof DAEMON_FOCUS_RUN_STATES)[number];

/** What `useFocusRun` sets today. */
export const LEGACY_FOCUS_RUN_STATES = ["idle", "running", "converged", "failed"] as const;
export type LegacyFocusRunState = (typeof LEGACY_FOCUS_RUN_STATES)[number];

const NON_TERMINAL: ReadonlySet<string> = new Set([
  "Initializing",
  "Sweeping",
  "Measuring",
  "Evaluating",
  "Moving",
  "Settling",
  "running",
]);

/** A run is in progress: Abort applies and RB-2 verdicts are provisional. */
export function isFocusRunActive(state: string | null | undefined): boolean {
  return typeof state === "string" && NON_TERMINAL.has(state);
}

/**
 * The run state `evaluateRb2` expects: "running" for every non-terminal
 * state, so its provisional rule and tests stay as they are (plan 4.3).
 */
export function rb2RunState(state: string | null | undefined): string {
  if (isFocusRunActive(state)) return "running";
  return typeof state === "string" ? state.toLowerCase() : "idle";
}

export interface FocusRunInput {
  state: string | null | undefined;
  /** Sweep positions measured and planned, when the client knows them. */
  sweep?: { done: number; total: number } | null;
  /** Why the run failed (the `POST /focus/run` error or `FOCUS_RUN_FAILED.error`). */
  reason?: string | null;
  /** `/focus/status` did not answer in time: the agent holds its lock for a whole sweep. */
  statusBlocked?: boolean;
  /** For the legacy "running" state: when the run started, and the clock. */
  startedAt?: number | null;
  now?: number;
}

function sweepText(sweep: FocusRunInput["sweep"]): string {
  if (!sweep || !isDisplayable(sweep.done) || !isDisplayable(sweep.total) || sweep.total <= 0) return "";
  return ` ${Math.trunc(sweep.done)}/${Math.trunc(sweep.total)}`;
}

export function mapFocusRun(input: FocusRunInput): StatusView {
  if (input.statusBlocked) {
    return { level: "unknown", label: "A sweep may be running (focus status is blocked during sweeps)" };
  }
  switch (input.state) {
    case "Idle":
    case "idle":
      return { level: "standby", label: "Idle" };
    case "Initializing":
      return { level: "active", label: "Initializing" };
    case "Sweeping":
      return { level: "active", label: `Sweeping${sweepText(input.sweep)}` };
    case "Measuring":
      return { level: "active", label: "Measuring" };
    case "Evaluating":
      return { level: "active", label: "Evaluating fit" };
    case "Moving":
      return { level: "active", label: "Moving to next position" };
    case "Settling":
      return { level: "active", label: "Settling" };
    case "Converged":
    case "converged":
      // Acceptance (RB-2) is shown separately.
      return { level: "normal", label: "Converged" };
    case "Failed":
    case "failed":
      return { level: "serious", label: withReason("Failed", input.reason) };
    case "Aborted":
      return { level: "caution", label: "Aborted" };
    case "running": {
      // No phase is known: only that this tab started a run, and for how long.
      const elapsed =
        isDisplayable(input.startedAt) && isDisplayable(input.now) ? formatClock(input.now - input.startedAt) : null;
      return { level: "active", label: "Autofocus running", ...(elapsed === null ? {} : { detail: elapsed }) };
    }
    case null:
    case undefined:
      return { level: "unknown", label: "Focus state unknown" };
    default:
      return { level: "unknown", label: `Focus state not recognised: ${input.state}` };
  }
}
