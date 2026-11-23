/*
 * Typographic characters used by every formatter (redesign plan 3.7).
 *
 * Inter has the thin spaces; JetBrains Mono lacks U+2009 and U+202F, so mono
 * text replaces them with U+00A0 (see `spaceFor`).
 */

/** U+2014. The only rendering of "no data" (plan 1.2, 3.7). */
export const NO_DATA = "—";
/** The accessible name that goes with `NO_DATA`. */
export const NO_DATA_LABEL = "no data";

/** U+2212, the real minus sign. Never a hyphen in displayed numbers. */
export const MINUS = "\u2212";
/** U+00A0. The separator in mono text, which has no thin space. */
export const NBSP = "\u00A0";
/** U+202F, a thin space that does not break. Digit groups and number–unit in proportional text. */
export const NARROW_NBSP = "\u202F";
/** U+00D7, the multiplication sign (`30 × 180 s`, `2×2`). */
export const TIMES = "×";
/** U+00B0, U+2032, U+2033. */
export const DEGREE = "°";
export const PRIME = "′";
export const DOUBLE_PRIME = "″";
/** U+00B7, the separator between chip and meta fragments ("Stale · 6 s"). */
export const MIDDOT = "·";

/** The fixed thin space for the context: U+202F in proportional text, U+00A0 in mono. */
export function spaceFor(mono: boolean | undefined): string {
  return mono ? NBSP : NARROW_NBSP;
}
