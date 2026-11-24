/*
 * Stop motion (redesign plan 5.4 item 12, 4.5 rule 3, D19, 6.0 D22).
 *
 * The header button, the immersive floating button, the palette and
 * Ctrl/Cmd+. all come here. It sends `mount.abort`, `focuser.abort` and,
 * when the daemon's HTTP API is reachable from this page, `focus/abort`, in
 * parallel, through the lifecycle (lib/commands/runner `stopMotion`).
 *
 * It is decided from the LAST KNOWN status (`lastGood`), never from
 * freshness: a stale or failing link must not take Stop away while the
 * mount may still be slewing. The only reason it is disabled is "No motion
 * devices connected": the last status this page saw showed neither a mount
 * nor a focuser connected (or no status ever arrived).
 *
 * Then it latches a banner built from the records' lifecycle words, until
 * the operator acknowledges it: "Stop sent 23:42:10 · mount: accepted ·
 * focuser: accepted. Motion resumes only on a new command." There is no
 * auto-restart. It is a software stop, not an e-stop.
 */

import { useMemo } from "react";
import { create } from "zustand";
import { REASONS, currentCommandTransport, type CommandTransport } from "@/lib/capabilities";
import { stopMotion, type StopHandle } from "@/lib/commands/runner";
import { commandStore, describe, levelOf, type CommandRecord } from "@/lib/commands/lifecycle";
import { rollUp, type StatusLevel } from "@/lib/status/vocabulary";
import { useStatusStore } from "@/lib/telemetry/statusStore";
import type { EquipmentState } from "@/types/achernar";
import { announce } from "./shellUi";

export const STOP_HELP = "Software stop: asks the mount, focuser and autofocus to halt. It is not an e-stop.";
export const STOP_RESUME = "Motion resumes only on a new command.";
export const STOP_LABEL = "Stop motion (mount, focuser, autofocus)";

export interface StopDecision {
  mount: boolean;
  focuser: boolean;
  /** `focus/abort`: daemon HTTP reachable from this page. Sent even when this tab started no sweep. */
  autofocus: boolean;
  enabled: boolean;
  /** Visible next to the disabled control. */
  reason: string | null;
}

/** The motion devices the last known status showed connected. */
export function motionDevices(lastGood: EquipmentState | undefined): { mount: boolean; focuser: boolean } {
  return { mount: lastGood?.mount?.connected === true, focuser: lastGood?.focuser?.connected === true };
}

/** What Stop would send, given the motion devices last seen connected. Pure. */
export function decideStopFrom(devices: { mount: boolean; focuser: boolean }, transport: CommandTransport | null): StopDecision {
  const { mount, focuser } = devices;
  if (transport === null) return { mount, focuser, autofocus: false, enabled: false, reason: REASONS.noTransport };
  const enabled = mount || focuser;
  return { mount, focuser, autofocus: transport === "direct", enabled, reason: enabled ? null : REASONS.noMotionDevices };
}

/** What Stop would send, from the last known status. Pure. */
export function decideStop(lastGood: EquipmentState | undefined, transport: CommandTransport | null): StopDecision {
  return decideStopFrom(motionDevices(lastGood), transport);
}

/** The decision for this page now. */
export function currentStopDecision(): StopDecision {
  return decideStop(useStatusStore.getState().lastGood, currentCommandTransport());
}

/** The decision, re-rendered as the last known status changes. */
export function useStopDecision(): StopDecision {
  // Select the two flags, not the snapshot object, so it does not re-render every second.
  const mount = useStatusStore((s) => s.lastGood?.mount?.connected === true);
  const focuser = useStatusStore((s) => s.lastGood?.focuser?.connected === true);
  return useMemo(() => decideStopFrom({ mount, focuser }, currentCommandTransport()), [mount, focuser]);
}

// ── The latch ────────────────────────────────────────────────────────────

export type StopTargetName = "mount" | "focuser" | "autofocus";

export interface StopLatchEntry {
  target: StopTargetName;
  action: StopHandle["action"];
  /** The lifecycle record, or null when the store refused to begin one. */
  recordId: string | null;
}

export interface StopLatch {
  sentAt: number;
  entries: readonly StopLatchEntry[];
}

interface StopLatchState {
  latch: StopLatch | null;
  set(latch: StopLatch): void;
  acknowledge(): void;
}

export const useStopLatch = create<StopLatchState>((set) => ({
  latch: null,
  set: (latch) => set({ latch }),
  acknowledge: () => set({ latch: null }),
}));

const TARGET_OF: Readonly<Record<StopHandle["action"], StopTargetName>> = {
  "mount.abort": "mount",
  "focuser.abort": "focuser",
  "focus.abort": "autofocus",
};

export function latchFrom(handles: readonly StopHandle[], sentAt: number): StopLatch {
  return {
    sentAt,
    entries: handles.map((h) => ({ target: TARGET_OF[h.action], action: h.action, recordId: h.handle.ok ? h.handle.id : null })),
  };
}

/**
 * Stop motion now. Returns false (and sends nothing) only when no motion
 * device is known; the reason is announced. Never gated on freshness or on
 * any in-flight command.
 */
export function sendStopMotion(now: number = Date.now()): boolean {
  const decision = currentStopDecision();
  if (!decision.enabled) {
    announce(decision.reason ?? REASONS.noMotionDevices);
    return false;
  }
  const handles = stopMotion({ mount: decision.mount, focuser: decision.focuser, autofocus: decision.autofocus });
  useStopLatch.getState().set(latchFrom(handles, now));
  announce(`Stop sent to ${handles.map((h) => TARGET_OF[h.action]).join(", ")}`);
  return true;
}

// ── Banner words ─────────────────────────────────────────────────────────

/** HH:MM:SS on this device's clock. */
export function localClock(ms: number): string {
  const d = new Date(ms);
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

/** The short lifecycle word for one record (plan 4.5 vocabulary). */
export function stopWord(record: CommandRecord | undefined): string {
  if (!record) return "not sent";
  switch (record.state) {
    case "idle":
    case "requested":
      return "requested";
    case "accepted":
    case "in-progress":
    case "not-verifiable":
      return "accepted";
    case "verified":
      return "verified";
    case "verified-late":
      return "verified · late";
    case "applied-differently":
      return "applied differently";
    case "verify-timeout":
      return "accepted, not confirmed";
    case "rejected":
      return `rejected: ${record.error?.code ?? record.error?.message ?? "the daemon refused"}`;
    case "not-sent":
      return `not sent: ${record.error?.message ?? "no transport"}`;
    case "indeterminate":
      return "no result (may have run)";
    case "aborted":
      return "aborted";
  }
}

export interface StopBannerView {
  level: StatusLevel;
  title: string;
  /** The records' plain-language or verbatim detail, when one was refused. */
  detail: string | null;
}

/** "Stop sent 23:42:10 · mount: accepted · focuser: accepted. Motion resumes only on a new command." */
export function stopBanner(latch: StopLatch, records: Readonly<Record<string, CommandRecord>>): StopBannerView {
  const parts = latch.entries.map((entry) => {
    const record = entry.recordId ? records[entry.recordId] : undefined;
    return `${entry.target}: ${stopWord(record)}`;
  });
  const title = `Stop sent ${localClock(latch.sentAt)} · ${parts.join(" · ")}. ${STOP_RESUME}`;
  const levels: StatusLevel[] = [];
  const details: string[] = [];
  for (const entry of latch.entries) {
    const record = entry.recordId ? records[entry.recordId] : undefined;
    if (!record) {
      levels.push("serious");
      continue;
    }
    levels.push(record.state === "not-verifiable" ? "normal" : levelOf(record));
    if (record.state === "rejected" || record.state === "not-sent" || record.state === "indeterminate") {
      const shown = describe(record, { now: Date.now() });
      const text = [shown.plain, shown.detail].filter(Boolean).join(" ");
      if (text) details.push(`${entry.target}: ${text}`);
    }
  }
  const level = rollUp(levels) ?? "active";
  return { level, title, detail: details.length ? details.join(" · ") : null };
}

/** The records the latch names, for a selector. */
export function latchRecords(latch: StopLatch | null): Readonly<Record<string, CommandRecord>> {
  const out: Record<string, CommandRecord> = {};
  if (!latch) return out;
  const all = commandStore.getState().records;
  for (const entry of latch.entries) if (entry.recordId && all[entry.recordId]) out[entry.recordId] = all[entry.recordId];
  return out;
}
