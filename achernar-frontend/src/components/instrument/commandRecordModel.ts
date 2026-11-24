/*
 * Which lifecycle record a control shows (redesign plan 4.5, 7.2). Pure
 * selectors over the command store.
 *
 * A button or field shows the newest record for its action(s) and target
 * when that record is still in flight (whoever started it: the viewport's
 * Start live view and the Camera tab's share one record), or when it was
 * created since `since` (the control was shown). Older finished records are
 * history for the Activity log, not for the control.
 */

import { isTerminal, type CommandRecord, type CommandStoreState } from "@/lib/commands/lifecycle";

type Records = Pick<CommandStoreState, "records" | "order">;

export function latestRecord(state: Records, actions: readonly string[], target: string, since: number): CommandRecord | null {
  for (let i = state.order.length - 1; i >= 0; i--) {
    const record = state.records[state.order[i]];
    if (!record || record.target !== target || !actions.includes(record.action)) continue;
    return !isTerminal(record.state) || record.createdAt >= since ? record : null;
  }
  return null;
}

/** The non-terminal record for this action and target (the duplicate block, plan 4.5 rule 2). */
export function inFlightRecord(state: Records, action: string, target?: string): CommandRecord | null {
  for (let i = state.order.length - 1; i >= 0; i--) {
    const record = state.records[state.order[i]];
    if (record && record.action === action && (target === undefined || record.target === target) && !isTerminal(record.state)) {
      return record;
    }
  }
  return null;
}
