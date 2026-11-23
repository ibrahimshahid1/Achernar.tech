/*
 * Truthful values (redesign plan 1.2 "Truthful state", 4.6).
 *
 * A daemon placeholder 0 is never a measurement. Formatters below accept
 * `null`, `undefined` and non-finite numbers and render them as `—`; the
 * helpers here decide whether a raw value may be shown at all.
 */

import { NO_DATA } from "./symbols";

/** A value that may be displayed: a finite number. */
export function isDisplayable(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

/**
 * Keep `value` only when there is evidence that the stage producing it ran
 * (for example the observation status, plan 4.6). Without that evidence a
 * daemon placeholder `0` becomes `null`, so it renders as `—`, never as "0".
 * A real 0 (no usable stars after a valid detection pass) passes through.
 */
export function asMeasurement(value: number | null | undefined, measured: boolean): number | null {
  if (!measured) return null;
  return isDisplayable(value) ? value : null;
}

/** Formatted text, or `—` when there is nothing to show. */
export function orNoData(text: string | null | undefined): string {
  return text === null || text === undefined || text === "" ? NO_DATA : text;
}
