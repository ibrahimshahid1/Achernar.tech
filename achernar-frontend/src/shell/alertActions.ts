/*
 * Where an alert's action goes (plan 4.7). The Camera tab owns Reconnect,
 * so the shell only takes the operator there.
 */

import type { AlertActionId } from "@/lib/alerts";

export const ALERT_ACTION_PATH: Readonly<Record<AlertActionId, string>> = {
  "reconnect-camera": "/observe?panel=camera",
  "open-equipment": "/equipment",
  "open-diagnostics": "/diagnostics",
};

export function alertActionPath(id: AlertActionId): string {
  return ALERT_ACTION_PATH[id];
}
