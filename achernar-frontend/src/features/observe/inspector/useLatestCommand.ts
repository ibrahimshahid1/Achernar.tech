/*
 * The lifecycle record a control shows: the newest for its actions and
 * target, while in flight or created since the control was shown
 * (components/instrument/commandRecordModel.ts).
 */

import { inFlightRecord, latestRecord } from "@/components/instrument/commandRecordModel";
import { useCommandStore, type CommandRecord } from "@/lib/commands/lifecycle";

export function useLatestCommand(actions: readonly string[], target: string, since: number): CommandRecord | null {
  return useCommandStore((state) => latestRecord(state, actions, target, since));
}

export function useInFlightCommand(action: string, target?: string): CommandRecord | null {
  return useCommandStore((state) => inFlightRecord(state, action, target));
}
