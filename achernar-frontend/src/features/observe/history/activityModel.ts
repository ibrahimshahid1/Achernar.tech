import { useMemo } from "react";
import { create } from "zustand";
import type { AlertCondition } from "@/lib/alerts";
import { actionRegistry } from "@/lib/commands/registry";
import {
  describe,
  isTerminal,
  useCommandStore,
  type ActivityEntry,
  type CommandRecord,
} from "@/lib/commands/lifecycle";
import type { StatusLevel } from "@/lib/status/vocabulary";

export interface ActivityRow {
  id: string;
  at: number;
  source: "Command" | "Capture" | "Alert" | "Camera" | "Link" | "Interface";
  device: string | null;
  action: string;
  level: StatusLevel;
  label: string;
  detail: string | null;
}

const MAX_EVENTS = 500;

export const useSessionEvents = create<{ rows: readonly ActivityRow[] }>(() => ({ rows: [] }));

export function recordSessionEvent(row: ActivityRow) {
  useSessionEvents.setState(({ rows }) => ({ rows: [...rows, row].slice(-MAX_EVENTS) }));
}

export function recordPaneError(name: string, message: string, at = Date.now()) {
  recordSessionEvent({
    at,
    id: `interface:${name}:${at}`,
    source: "Interface",
    device: null,
    action: name,
    level: "serious",
    label: `${name} failed to render`,
    detail: message,
  });
}

export function alertRow(alert: AlertCondition, at: number): ActivityRow {
  const device =
    alert.source === "device"
      ? (alert.key.split(":").at(-1) ?? null)
      : alert.source === "camera" || alert.source === "preview" || alert.source === "capture"
        ? "camera"
        : null;
  return {
    id: `alert:${alert.key}:${at}`,
    at,
    source: "Alert",
    device,
    action: alert.source,
    level: alert.severity,
    label: alert.title,
    detail: alert.evidence,
  };
}

function commandDevice(record: Pick<CommandRecord, "action" | "target" | "payload">) {
  const target = record.target.split(":")[0];
  if (typeof record.payload.equipment_type === "string") return record.payload.equipment_type;
  if (record.action.startsWith("focus.")) return "focuser";
  return target === "rig" || record.action.startsWith("equipment.") ? null : target;
}

function settledRow(entry: ActivityEntry): ActivityRow {
  return {
    id: `${entry.recordId}:${entry.state}:${entry.at}`,
    at: entry.at,
    source: "Command",
    device: commandDevice(entry),
    action: entry.action,
    level: entry.level,
    label: entry.label,
    detail: entry.error?.message ?? null,
  };
}

/** Combine the lifecycle's settled journal with one row for each outstanding action. */
export function activityRows(
  events: readonly ActivityRow[],
  settled: readonly ActivityEntry[],
  pending: readonly CommandRecord[],
): ActivityRow[] {
  const inFlight: ActivityRow[] = pending.map((record) => {
    const display = describe(record, { actionLabel: actionRegistry.get(record.action)?.label });
    return {
      id: record.id,
      at: record.history.at(-1)?.at ?? record.createdAt,
      source: "Command",
      device: commandDevice(record),
      action: record.action,
      level: display.level,
      label: display.label,
      detail: display.detail ?? display.plain,
    };
  });
  return [...events, ...settled.map(settledRow), ...inFlight].sort((a, b) => b.at - a.at);
}

export function useActivityRows(): ActivityRow[] {
  const events = useSessionEvents((store) => store.rows);
  const settled = useCommandStore((store) => store.activity);
  const records = useCommandStore((store) => store.records);
  return useMemo(
    () =>
      activityRows(
        events,
        settled,
        Object.values(records).filter((record) => !isTerminal(record.state)),
      ),
    [events, settled, records],
  );
}
