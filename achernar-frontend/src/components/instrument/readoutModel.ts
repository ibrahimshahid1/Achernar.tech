/*
 * Readout state rule (redesign plan 1.2 "Truthful state", 4.8).
 */

import { isDisplayable } from "@/lib/format";

export type ReadoutState = "live" | "stale" | "unknown" | "unavailable" | "unsupported" | "estimate";

/** The state actually rendered: a live or estimated value that is not a finite number is unknown, never 0. */
export function effectiveReadoutState(state: ReadoutState, value: number | null | undefined): ReadoutState {
  if ((state === "live" || state === "estimate") && !isDisplayable(value)) return "unknown";
  return state;
}
