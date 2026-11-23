/*
 * Ages, durations, elapsed clocks and timestamps (redesign plan 3.7, 4.6).
 *
 * Ages floor: 6.9 s old reads "6 s". Below one second they keep one decimal
 * ("0.4 s"), which is what a Live link chip shows. Ages and durations keep
 * the two largest units ("1 min 5 s", "1 h 23 min"). Unknown gives `—`.
 */

import { isDisplayable } from "./measurement";
import { MINUS, NBSP, NO_DATA, spaceFor } from "./symbols";

const SECOND = 1000;
const MINUTE = 60 * SECOND;
const HOUR = 60 * MINUTE;
const DAY = 24 * HOUR;

const pad2 = (n: number) => String(n).padStart(2, "0");

export interface AgeOptions {
  mono?: boolean;
}

/**
 * An age or duration in milliseconds: "0.4 s", "6 s", "1 min 5 s", "12 min",
 * "1 h 23 min", "2 d 3 h". A negative age (a source clock ahead of ours)
 * clamps to zero; clock skew is reported elsewhere (plan 4.6).
 */
export function formatAge(ms: number | null | undefined, options: AgeOptions = {}): string {
  if (!isDisplayable(ms)) return NO_DATA;
  const sp = spaceFor(options.mono);
  const t = Math.max(0, ms);
  if (t < SECOND) return `${(Math.floor(t / 100) / 10).toFixed(1)}${sp}s`;
  if (t < MINUTE) return `${Math.floor(t / SECOND)}${sp}s`;
  const join = (a: number, ua: string, b: number, ub: string) =>
    b > 0 ? `${a}${sp}${ua}${NBSP}${b}${sp}${ub}` : `${a}${sp}${ua}`;
  if (t < 10 * MINUTE) return join(Math.floor(t / MINUTE), "min", Math.floor((t % MINUTE) / SECOND), "s");
  if (t < HOUR) return `${Math.floor(t / MINUTE)}${sp}min`;
  if (t < DAY) return join(Math.floor(t / HOUR), "h", Math.floor((t % HOUR) / MINUTE), "min");
  return join(Math.floor(t / DAY), "d", Math.floor((t % DAY) / HOUR), "h");
}

/** "6 s ago". */
export function formatAgo(ms: number | null | undefined, options: AgeOptions = {}): string {
  const age = formatAge(ms, options);
  return age === NO_DATA ? NO_DATA : `${age} ago`;
}

/** Durations use the same units as ages. */
export const formatDuration = formatAge;

/** An elapsed clock for "Working… 00:12" and "Link lost · 00:42": MM:SS, or HH:MM:SS past an hour. */
export function formatClock(ms: number | null | undefined): string {
  if (!isDisplayable(ms)) return NO_DATA;
  const total = Math.floor(Math.max(0, ms) / SECOND);
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  return h > 0 ? `${pad2(h)}:${pad2(m)}:${pad2(s)}` : `${pad2(m)}:${pad2(s)}`;
}

export type TimeZoneChoice = "utc" | "local";

/**
 * ISO date, 24 h clock, explicit zone: "2026-10-15 03:42:10 UTC", or in local
 * time "2026-10-15 05:42:10 UTC+02:00".
 */
export function formatTimestamp(epochMs: number | null | undefined, zone: TimeZoneChoice = "utc"): string {
  if (!isDisplayable(epochMs)) return NO_DATA;
  const d = new Date(epochMs);
  if (Number.isNaN(d.getTime())) return NO_DATA;
  if (zone === "utc") {
    return `${d.getUTCFullYear()}-${pad2(d.getUTCMonth() + 1)}-${pad2(d.getUTCDate())} ` +
      `${pad2(d.getUTCHours())}:${pad2(d.getUTCMinutes())}:${pad2(d.getUTCSeconds())} UTC`;
  }
  const offset = -d.getTimezoneOffset();
  const sign = offset < 0 ? MINUS : "+";
  const abs = Math.abs(offset);
  return `${d.getFullYear()}-${pad2(d.getMonth() + 1)}-${pad2(d.getDate())} ` +
    `${pad2(d.getHours())}:${pad2(d.getMinutes())}:${pad2(d.getSeconds())} ` +
    `UTC${sign}${pad2(Math.floor(abs / 60))}:${pad2(abs % 60)}`;
}
