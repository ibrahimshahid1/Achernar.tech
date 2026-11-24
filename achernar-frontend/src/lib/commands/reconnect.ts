/*
 * The last `409 camera_reconnect_required` (plan 4.3, 6.1.4, S16).
 *
 * The daemon refuses live view and capture on a connection whose stream state
 * is uncertain until a new `connection_id` appears. The refusal can arrive
 * before `/status` shows activity `error`, so it is remembered here: the
 * capability context (`reconnectRequiredFor`) and the alert feed
 * (`CameraAlertFacts.reconnectRejection`) both read it, and both drop it once
 * the camera's connection id changes.
 */

import { create } from "zustand";
import { onReconnectRequired } from "./runner";

export interface ReconnectRejection {
  /** The camera connection the refusal applied to; null when none was known. */
  connectionId: string | null;
  at: number;
  message: string | null;
}

interface ReconnectState {
  rejection: ReconnectRejection | null;
  note(rejection: ReconnectRejection): void;
  clear(): void;
}

export const useReconnectStore = create<ReconnectState>((set) => ({
  rejection: null,
  note: (rejection) => set({ rejection }),
  clear: () => set({ rejection: null }),
}));

onReconnectRequired((connectionId, at, message) => {
  useReconnectStore.getState().note({ connectionId, at, message });
});

/**
 * The rejection while it still applies: the camera's current connection is
 * the one refused. `currentConnectionId` undefined means "unknown right now"
 * (stale status), which keeps it.
 */
export function activeReconnectRejection(
  rejection: ReconnectRejection | null,
  currentConnectionId: string | null | undefined,
): ReconnectRejection | null {
  if (!rejection) return null;
  if (currentConnectionId === undefined) return rejection;
  return rejection.connectionId !== null && rejection.connectionId === currentConnectionId ? rejection : null;
}
