/*
 * The freshness gate for daemon status (redesign plan 4.6): a status is shown
 * only when the last fetch succeeded at most 4 s ago and the relay does not
 * report it stale or the daemon disconnected. The logic is unchanged from the
 * per-component hook it came from; hooks/useDaemonStatus.ts re-exports it, so
 * its test and callers keep their import. It lives here so statusStore and the
 * hook do not import each other.
 */

import type { EquipmentState } from "@/types/achernar";

export function freshEquipmentStatus(
  status: EquipmentState | undefined,
  failed: boolean,
  updatedAt: number,
  now: number,
): EquipmentState | undefined {
  if (!status || failed || !updatedAt || now - updatedAt > 4000 || status.telemetry_stale || status.daemon_connected === false) return undefined;
  return status;
}
