/*
 * NumberField draft logic (redesign plan 4.5 rule 1, 7.2). Pure and tested.
 *
 * The field holds a text draft that is never sent until it is committed
 * (Enter, blur, Apply). While the draft is clean the field shows the value
 * it is given, which for hardware is the readback: after a commit it keeps
 * showing the readback until a new one arrives, so the request is never
 * presented as applied ("Readback beats request").
 */

import { formatNumber, formatQuantity, parseNumberInput, roundTo } from "@/lib/format";

export interface NumberConstraints {
  min?: number;
  max?: number;
  /** Increment for the step buttons and arrow keys. Default 1. */
  step?: number;
  /** Decimals the value is rounded and shown with. */
  precision: number;
  unit?: string;
}

export type DraftCheck =
  | { ok: true; value: number }
  | { ok: false; error: string; kind: "parse" | "range" };

function bound(value: number, c: NumberConstraints): string {
  return c.unit ? formatQuantity(value, c.unit, { decimals: c.precision }) : formatNumber(value, { decimals: c.precision });
}

/** Parses and range-checks a draft. The value is rounded to `precision` first. */
export function checkDraft(text: string, c: NumberConstraints): DraftCheck {
  const parsed = parseNumberInput(text);
  if (parsed === null) return { ok: false, error: "Enter a number", kind: "parse" };
  const value = roundTo(parsed, c.precision);
  if (c.min !== undefined && value < c.min) return { ok: false, error: `Minimum is ${bound(c.min, c)}`, kind: "range" };
  if (c.max !== undefined && value > c.max) return { ok: false, error: `Maximum is ${bound(c.max, c)}`, kind: "range" };
  return { ok: true, value };
}

/** The number a draft currently reads as, or `null` if it is not a number yet. */
export function parseDraftValue(text: string): number | null {
  return parseNumberInput(text);
}

/** The editable text for a value: ASCII digits, a plain "-", no grouping, so it can be edited. */
export function draftText(value: number | null | undefined, precision: number): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "";
  return roundTo(value, precision).toFixed(Math.max(0, precision));
}

/**
 * The draft after one step up (+1) or down (−1), clamped to the range.
 * Steps from the parsed draft when it is a number, otherwise from `fallback`
 * (the current value), otherwise from `min` or 0.
 */
export function stepDraft(text: string, direction: 1 | -1, c: NumberConstraints, fallback: number | null): string {
  const step = c.step && c.step > 0 ? c.step : 1;
  const base = parseNumberInput(text) ?? fallback ?? c.min ?? 0;
  let next = roundTo(base + direction * step, c.precision);
  if (c.min !== undefined) next = Math.max(c.min, next);
  if (c.max !== undefined) next = Math.min(c.max, next);
  return draftText(next, c.precision);
}

export interface DraftState {
  /** `null` while clean: the field shows the given value. */
  text: string | null;
  error: string | null;
}

export const CLEAN: DraftState = { text: null, error: null };

export type DraftEvent =
  | { type: "edit"; text: string }
  | { type: "step"; direction: 1 | -1 }
  | { type: "revert" }
  | { type: "commit" };

export interface DraftResult {
  state: DraftState;
  /** Set when the event commits a value that differs from the current one. */
  commit: number | null;
}

/**
 * The draft state machine.
 * - edit: keep the text; range errors show while typing, parse errors only on commit.
 * - step: move the draft by one step (it stays a draft until committed).
 * - revert: back to clean (Escape).
 * - commit: a valid draft becomes clean and is reported when it differs from
 *   the current value; an invalid draft stays, with its error shown inline.
 */
export function reduceDraft(state: DraftState, event: DraftEvent, value: number | null, c: NumberConstraints): DraftResult {
  switch (event.type) {
    case "edit": {
      const check = checkDraft(event.text, c);
      const error = !check.ok && check.kind === "range" ? check.error : null;
      return { state: { text: event.text, error }, commit: null };
    }
    case "step": {
      const text = stepDraft(state.text ?? draftText(value, c.precision), event.direction, c, value);
      return { state: { text, error: null }, commit: null };
    }
    case "revert":
      return { state: CLEAN, commit: null };
    case "commit": {
      if (state.text === null) return { state, commit: null };
      const check = checkDraft(state.text, c);
      if (!check.ok) return { state: { text: state.text, error: check.error }, commit: null };
      const current = value === null || !Number.isFinite(value) ? null : roundTo(value, c.precision);
      return { state: CLEAN, commit: current === check.value ? null : check.value };
    }
  }
}
