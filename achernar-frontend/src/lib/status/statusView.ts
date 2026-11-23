/*
 * The output of every status mapper (redesign plan 4.3, 7.3).
 *
 * A StatusView spreads straight into StatusChip: `<StatusChip {...view} />`.
 * The extra fields (`action`, `provisional`) are for the row or card that
 * hosts the chip; StatusChip ignores them.
 */

import { formatAge, MIDDOT } from "@/lib/format";
import type { StatusLevel } from "./vocabulary";

/** An action the host row offers alongside this state. */
export type StatusAction = "reconnect";

export interface StatusView {
  level: StatusLevel;
  /** The display words. Never one of the banned bare words (plan 4.4). */
  label: string;
  /** Rendered after the label as " · detail". */
  detail?: string;
  /** Epoch ms the state has held since; the chip renders the age against its clock. */
  since?: number | null;
  /** An age in ms, when the mapper already computed it against `now`. */
  age?: number | null;
  /** The host offers this action with the state (Reconnect for a lost or uncertain device). */
  action?: StatusAction;
  /** The verdict can still change (RB-2 while the sweep is collecting). */
  provisional?: boolean;
}

/**
 * An automation tag (plan 4.2 rule 6): an outlined label, not a severity, so it
 * carries no level and never takes part in a roll-up.
 */
export interface AutomationTag {
  kind: "automation-tag";
  label: "SHADOW";
}

/** Words that never stand alone as a label (plan 4.4). */
export const BANNED_BARE_WORDS = [
  "nominal",
  "running",
  "streaming",
  "online",
  "offline",
  "active",
  "ready",
  "ok",
] as const;

const BANNED: ReadonlySet<string> = new Set(BANNED_BARE_WORDS);

/** True when `label`, trimmed and case-folded, is just one of the banned words. */
export function isBannedBareLabel(label: string): boolean {
  return BANNED.has(label.trim().toLowerCase());
}

/**
 * The chip's text as StatusChip renders it: label, then " · detail", then
 * " · age". `since` needs `now`; without it the age is left out. Used for
 * announcements, alert titles and tests.
 */
export function statusText(view: StatusView, now?: number): string {
  let text = view.label;
  if (view.detail !== undefined && view.detail !== "") text += ` ${MIDDOT} ${view.detail}`;
  const ageMs =
    view.age !== undefined && view.age !== null
      ? view.age
      : view.since !== undefined && view.since !== null && now !== undefined
        ? now - view.since
        : null;
  if (ageMs !== null) text += ` ${MIDDOT} ${formatAge(ageMs)}`;
  return text;
}

/** Parses an ISO timestamp from the daemon to epoch ms; `null` when absent or invalid. */
export function epochMs(iso: string | null | undefined): number | null {
  if (!iso) return null;
  const ms = Date.parse(iso);
  return Number.isFinite(ms) ? ms : null;
}

/** A non-empty, trimmed reason string, or `null`. Daemon reasons are shown verbatim otherwise. */
export function reasonText(reason: string | null | undefined): string | null {
  if (typeof reason !== "string") return null;
  const trimmed = reason.trim();
  return trimmed === "" ? null : trimmed;
}

/** "Prefix: reason", or the fallback when there is no reason. */
export function withReason(prefix: string, reason: string | null | undefined, fallback: string = prefix): string {
  const text = reasonText(reason);
  return text === null ? fallback : `${prefix}: ${text}`;
}
