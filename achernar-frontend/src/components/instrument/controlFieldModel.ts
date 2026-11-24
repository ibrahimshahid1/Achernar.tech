/*
 * ControlField helpers (redesign plan 6.1.4, 7.2). Pure.
 *
 * The words a generated camera control shows. The value text matches the
 * `camera.set_parameter` verifier's (lib/commands/verify.ts), so a field's
 * value and its "Applied 248 (asked 250)" chip never disagree on units or
 * decimals.
 */

import type { CamParam } from "@/api/achernar";
import { formatNumber, withUnit } from "@/lib/format";

/** A selection whose label says the driver could not name the value (kept from CameraControls). */
export const UNKNOWN_CHOICE = /^unknown value\b/i;

/** "white_balance" → "White Balance" (CameraControls `humanize`, unchanged). */
export function humanize(name: string): string {
  return name.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

export function controlLabel(param: Pick<CamParam, "name" | "label">): string {
  return param.label ?? humanize(param.name);
}

/** Not a selection and not a switch: a quantity (number, msec, percent, kelvin, celsius). */
export function isNumericKind(kind: string): boolean {
  return kind !== "selection" && kind !== "bool";
}

export type ControlFieldKind = "read-only" | "bool" | "selection" | "number";

/**
 * Which editor a control gets. A selection without choices has no labels to
 * show, so it falls back to its number, as CameraControls did.
 */
export function controlFieldKind(param: Pick<CamParam, "kind" | "read_only" | "choices">): ControlFieldKind {
  if (param.read_only) return "read-only";
  if (param.kind === "bool") return "bool";
  if (param.kind === "selection" && param.choices.length > 0) return "selection";
  return "number";
}

/** The control's unit: the daemon's, else the one its kind implies. */
export function controlUnit(param: Pick<CamParam, "kind" | "unit">): string | undefined {
  if (param.unit) return param.unit;
  if (param.kind === "msec") return "ms";
  if (param.kind === "percent") return "%";
  return undefined;
}

/** Decimals a step implies, as the verifier counts them: 1 → 0, 0.1 → 1, 0.25 → 1, 0.01 → 2. */
export function controlPrecision(step: number): number {
  if (!(step > 0) || step >= 1) return 0;
  return Math.min(6, Math.ceil(-Math.log10(step) - 1e-9));
}

/** The step the editor uses: the daemon's when positive, else 1. */
export function controlStep(param: Pick<CamParam, "step">): number {
  return param.step > 0 ? param.step : 1;
}

/** "1/125", "on", "248", "12.5 %": a value as the operator reads it. */
export function controlValueText(param: Pick<CamParam, "kind" | "step" | "choices" | "unit">, value: number): string {
  if (param.kind === "selection") return param.choices?.[Math.round(value)] ?? `choice ${value}`;
  if (param.kind === "bool") return value > 0.5 ? "on" : "off";
  return withUnit(formatNumber(value, { decimals: controlPrecision(param.step) }), controlUnit(param));
}
