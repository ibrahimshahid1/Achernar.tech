/*
 * The alert store's state (without its actions) and the shared clock, for
 * the banner, the bell and the Alert Center.
 */

import { useShallow } from "zustand/react/shallow";
import { useAlertStore, type AlertState } from "@/lib/alerts";
import { useStatusStore } from "@/lib/telemetry/statusStore";

export function useAlertState(): { state: AlertState; now: number } {
  const state = useAlertStore(useShallow((s) => ({ entries: s.entries, shelves: s.shelves, raises: s.raises, suppressed: s.suppressed })));
  const now = useStatusStore((s) => s.now);
  return { state, now };
}
