/*
 * Right ascension and declination (redesign plan 3.7).
 *
 * RA `05h 34m 31.9s`, zero-padded. Dec always signed, `+22° 00′ 52″`. Both
 * round once on the smallest unit, so 59.96 s carries into the minute instead
 * of printing "60.0s". Parsing (SexagesimalField) arrives with its component.
 */

import { isDisplayable } from "./measurement";
import { DEGREE, DOUBLE_PRIME, MINUS, NBSP, NO_DATA, PRIME } from "./symbols";

const pad2 = (n: number) => String(n).padStart(2, "0");

function seconds(units: number, scale: number, decimals: number): string {
  const value = units / scale;
  const text = value.toFixed(decimals);
  const [i, f] = text.split(".");
  return pad2(Number(i)) + (f !== undefined ? "." + f : "");
}

/** RA in hours. Wrapped into [0, 24). */
export function formatRA(hours: number | null | undefined, options: { decimals?: number } = {}): string {
  if (!isDisplayable(hours)) return NO_DATA;
  const decimals = Math.max(0, Math.min(3, options.decimals ?? 1));
  const scale = 10 ** decimals;
  const day = 24 * 3600 * scale;
  const total = ((Math.round(hours * 3600 * scale) % day) + day) % day;
  const h = Math.floor(total / (3600 * scale));
  const m = Math.floor((total % (3600 * scale)) / (60 * scale));
  const s = total % (60 * scale);
  return `${pad2(h)}h${NBSP}${pad2(m)}m${NBSP}${seconds(s, scale, decimals)}s`;
}

/** Dec in degrees. Always signed; U+2212 for south. */
export function formatDec(degrees: number | null | undefined, options: { decimals?: number } = {}): string {
  if (!isDisplayable(degrees)) return NO_DATA;
  const decimals = Math.max(0, Math.min(2, options.decimals ?? 0));
  const scale = 10 ** decimals;
  const total = Math.round(Math.abs(degrees) * 3600 * scale);
  const sign = degrees < 0 && total !== 0 ? MINUS : "+";
  const d = Math.floor(total / (3600 * scale));
  const m = Math.floor((total % (3600 * scale)) / (60 * scale));
  const s = total % (60 * scale);
  return `${sign}${pad2(d)}${DEGREE}${NBSP}${pad2(m)}${PRIME}${NBSP}${seconds(s, scale, decimals)}${DOUBLE_PRIME}`;
}
