/*
 * Quantities with units (redesign plan 3.7, NIST SP 811 §7.2).
 *
 * A space separates the number from the unit symbol, except for the plane
 * angle symbols ° ′ ″. The space is fixed and thin (U+202F) in proportional
 * text and U+00A0 in mono text. Unknown values give `—`.
 */

import { isDisplayable } from "./measurement";
import { formatNumber, type NumberFormatOptions } from "./number";
import { DEGREE, DOUBLE_PRIME, NBSP, NO_DATA, PRIME, TIMES, spaceFor } from "./symbols";

const UNSPACED_UNITS: ReadonlySet<string> = new Set([DEGREE, PRIME, DOUBLE_PRIME]);

/** Whether NIST puts a space between a number and this unit symbol. */
export function unitTakesSpace(unit: string): boolean {
  return !UNSPACED_UNITS.has(unit);
}

/** The characters between a number and `unit`: "" for ° ′ ″, otherwise a fixed thin space. */
export function unitSeparator(unit: string, mono?: boolean): string {
  return unitTakesSpace(unit) ? spaceFor(mono) : "";
}

/** `2.84 px`, `−12.4 °C`, `45.2°`. */
export function formatQuantity(
  value: number | null | undefined,
  unit: string,
  options: NumberFormatOptions = {},
): string {
  if (!isDisplayable(value)) return NO_DATA;
  return formatNumber(value, options) + unitSeparator(unit, options.mono) + unit;
}

/** Appends a unit to already formatted digits (a Readout formatter's output). */
export function withUnit(digits: string, unit: string | undefined, mono?: boolean): string {
  if (!unit || digits === NO_DATA) return digits;
  return digits + unitSeparator(unit, mono) + unit;
}

const SHUTTER_LABEL = /^\d+(\.\d+)?(\/\d+(\.\d+)?)?$/;

/**
 * Exposure time. A camera shutter label ("1/250", "30", "bulb") is shown as
 * the camera gave it, with " s" appended only when it is numeric. A number of
 * seconds uses its shortest exact form ("120 s", "0.5 s").
 */
export function formatExposure(
  exposure: number | string | null | undefined,
  options: Pick<NumberFormatOptions, "decimals" | "mono"> = {},
): string {
  const sep = spaceFor(options.mono);
  if (typeof exposure === "string") {
    const label = exposure.trim();
    if (label === "") return NO_DATA;
    return SHUTTER_LABEL.test(label) ? `${label}${sep}s` : label;
  }
  if (!isDisplayable(exposure)) return NO_DATA;
  if (options.decimals !== undefined) return formatQuantity(exposure, "s", options);
  const decimals = shortestDecimals(exposure);
  return formatQuantity(exposure, "s", { decimals, mono: options.mono });
}

function shortestDecimals(value: number): number {
  const text = String(Number(value.toPrecision(6)));
  if (text.includes("e")) return 6;
  const dot = text.indexOf(".");
  return dot < 0 ? 0 : text.length - dot - 1;
}

/** Frame sets: `30 × 180 s`. */
export function formatFrameSet(
  count: number | null | undefined,
  exposureSeconds: number | string | null | undefined,
  options: Pick<NumberFormatOptions, "mono"> = {},
): string {
  if (!isDisplayable(count)) return NO_DATA;
  const exposure = formatExposure(exposureSeconds, options);
  if (exposure === NO_DATA) return NO_DATA;
  return `${formatNumber(count, { mono: options.mono })}${NBSP}${TIMES}${NBSP}${exposure}`;
}

/** Binning: `2×2` (no spaces). */
export function formatBinning(x: number | null | undefined, y: number | null | undefined = x): string {
  if (!isDisplayable(x) || !isDisplayable(y)) return NO_DATA;
  return `${Math.trunc(x)}${TIMES}${Math.trunc(y)}`;
}

/** Temperature: `−12.4 °C`. */
export function formatTemperature(celsius: number | null | undefined, options: NumberFormatOptions = {}): string {
  return formatQuantity(celsius, `${DEGREE}C`, { decimals: 1, ...options });
}

/** Plane angle in decimal degrees: `45.2°`. */
export function formatAngle(degrees: number | null | undefined, options: NumberFormatOptions = {}): string {
  return formatQuantity(degrees, DEGREE, { decimals: 1, ...options });
}

/** Star width in pixels: `2.84 px`. */
export function formatPixels(px: number | null | undefined, options: NumberFormatOptions = {}): string {
  return formatQuantity(px, "px", { decimals: 2, ...options });
}

/** Star width in arcseconds: `3.12″` (only when the pixel scale is known). */
export function formatArcsec(arcsec: number | null | undefined, options: NumberFormatOptions = {}): string {
  return formatQuantity(arcsec, DOUBLE_PRIME, { decimals: 2, ...options });
}

/** Focuser position: `12 450 steps`. */
export function formatSteps(steps: number | null | undefined, options: Pick<NumberFormatOptions, "mono"> = {}): string {
  return formatQuantity(steps, "steps", { decimals: 0, mono: options.mono });
}

/** Percent, spaced as NIST requires: `25 %`. */
export function formatPercent(percent: number | null | undefined, options: NumberFormatOptions = {}): string {
  return formatQuantity(percent, "%", { decimals: 0, ...options });
}

/** Prefix an estimate: `est. 42 of 120 s`. `—` stays `—`. */
export function formatEstimate(text: string): string {
  return text === NO_DATA ? NO_DATA : `est. ${text}`;
}

/** Wall-clock progress estimate: `est. 42 of 120 s`. */
export function formatEstimatedProgress(
  elapsedSeconds: number | null | undefined,
  totalSeconds: number | null | undefined,
  options: Pick<NumberFormatOptions, "mono"> = {},
): string {
  if (!isDisplayable(elapsedSeconds) || !isDisplayable(totalSeconds)) return NO_DATA;
  const elapsed = formatNumber(Math.max(0, Math.floor(elapsedSeconds)), { mono: options.mono });
  return formatEstimate(`${elapsed} of ${formatExposure(totalSeconds, options)}`);
}
