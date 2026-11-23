/*
 * Number formatting (redesign plan 3.6, 3.7).
 *
 * Fixed decimals, the U+2212 minus, and NIST SP 811 digit grouping: groups of
 * three separated by a fixed thin space, only when a side of the decimal
 * marker has five digits or more ("12 450", but "4500").
 */

import { isDisplayable } from "./measurement";
import { MINUS, NO_DATA, spaceFor } from "./symbols";

export interface NumberFormatOptions {
  /** Fixed number of decimals. Default 0. */
  decimals?: number;
  /** Prefix positive values with "+" (zero stays unsigned). */
  signed?: boolean;
  /** Group digits at five or more. Default true. */
  group?: boolean;
  /** Mono context: U+00A0 replaces the thin space, which JetBrains Mono lacks. */
  mono?: boolean;
}

/** Where a formatted number is drawn. Formatters use it to pick separators. */
export interface FormatContext {
  mono?: boolean;
}

/**
 * Formats the number part of a readout. Units are added by the caller (the
 * Readout renders them in their own span), so a Formatter returns digits only.
 */
export type Formatter = (value: number, context?: FormatContext) => string;

const MAX_DECIMALS = 12;

function groupInteger(digits: string, sep: string): string {
  if (digits.length < 5) return digits;
  let out = "";
  for (let i = 0; i < digits.length; i++) {
    if (i > 0 && (digits.length - i) % 3 === 0) out += sep;
    out += digits[i];
  }
  return out;
}

function groupFraction(digits: string, sep: string): string {
  if (digits.length < 5) return digits;
  const groups: string[] = [];
  for (let i = 0; i < digits.length; i += 3) groups.push(digits.slice(i, i + 3));
  return groups.join(sep);
}

/** Formats a number for display. `null`, `undefined`, NaN and ±Infinity give `—`. */
export function formatNumber(value: number | null | undefined, options: NumberFormatOptions = {}): string {
  if (!isDisplayable(value)) return NO_DATA;
  const decimals = Math.min(MAX_DECIMALS, Math.max(0, Math.trunc(options.decimals ?? 0)));
  const text = Math.abs(value).toFixed(decimals);
  // A value that rounds to zero carries no sign: never "−0.0".
  const isZero = Number(text) === 0;
  const sign = isZero ? "" : value < 0 ? MINUS : options.signed ? "+" : "";
  if (options.group === false || text.includes("e")) return sign + text;
  const sep = spaceFor(options.mono);
  const [intPart, fracPart] = text.split(".");
  const grouped = groupInteger(intPart, sep) + (fracPart !== undefined ? "." + groupFraction(fracPart, sep) : "");
  return sign + grouped;
}

/** A Formatter with fixed decimals, for a Readout column. */
export function fixed(decimals: number, options: Omit<NumberFormatOptions, "decimals" | "mono"> = {}): Formatter {
  return (value, context) => formatNumber(value, { ...options, decimals, mono: context?.mono });
}

/** Rounds to `decimals` places, without the toFixed string round trip at call sites. */
export function roundTo(value: number, decimals: number): number {
  const factor = 10 ** Math.max(0, Math.trunc(decimals));
  return Math.round(value * factor) / factor;
}

const NUMBER_PATTERN = /^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/i;

/**
 * Parses what a person typed into a numeric field. Accepts the U+2212 minus,
 * digit-group spaces (regular, U+00A0, U+2009, U+202F), and a decimal comma
 * when no point is present. Returns `null` for anything that is not a number.
 */
export function parseNumberInput(text: string): number | null {
  let s = text.trim().replace(/[\s\u00A0\u2009\u202F]/g, "").replace(/\u2212/g, "-");
  if (s === "") return null;
  if (s.includes(",")) {
    if (s.includes(".")) s = s.replace(/,/g, "");
    else if ((s.match(/,/g) ?? []).length === 1) s = s.replace(",", ".");
    else return null;
  }
  if (!NUMBER_PATTERN.test(s)) return null;
  const value = Number(s);
  return Number.isFinite(value) ? value : null;
}
