/*
 * The Observe inspector's size per window class (plan 6.1.1 layout table,
 * 6.0 "Layout persistence"). Sizes and collapsed state persist per class in
 * localStorage["achernar.layout.v1"], under the `observe` key only, with
 * every access in try/catch: other keys in the same record are kept.
 */

import type { WidthClass } from "@/lib/layout/useWindowClass";

export const LAYOUT_KEY = "achernar.layout.v1";

/** Below 840 px the inspector is a right Sheet. */
export type InspectorClass = "xl" | "large" | "expanded" | "sheet";

export interface InspectorSpec {
  defaultPx: number;
  minPx: number;
  maxPx: number;
}

export const INSPECTOR_SPECS: Readonly<Record<Exclude<InspectorClass, "sheet">, InspectorSpec>> = {
  xl: { defaultPx: 340, minPx: 280, maxPx: 440 },
  large: { defaultPx: 320, minPx: 280, maxPx: 400 },
  expanded: { defaultPx: 300, minPx: 260, maxPx: 360 },
};

/** The Sheet's width cap (plan 6.1.1, 600–839 row). */
export const SHEET_MAX_PX = 360;

/** If the viewport would drop below this, the inspector collapses (plan 6.1.1). */
export const MIN_VIEWPORT = { width: 480, height: 320 } as const;

export function inspectorClass(width: WidthClass, extraLarge: boolean): InspectorClass {
  if (width === "large") return extraLarge ? "xl" : "large";
  if (width === "expanded") return "expanded";
  return "sheet";
}

export interface InspectorLayout {
  sizePx: number;
  collapsed: boolean;
}

export interface LayoutStorage {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
}

function storage(): LayoutStorage | null {
  try {
    return typeof localStorage === "undefined" ? null : localStorage;
  } catch {
    return null;
  }
}

function readRecord(store: LayoutStorage | null): Record<string, unknown> {
  try {
    const raw: unknown = JSON.parse(store?.getItem(LAYOUT_KEY) ?? "{}");
    return raw !== null && typeof raw === "object" && !Array.isArray(raw) ? (raw as Record<string, unknown>) : {};
  } catch {
    return {};
  }
}

function clampSize(value: unknown, spec: InspectorSpec): number {
  return typeof value === "number" && Number.isFinite(value) ? Math.min(spec.maxPx, Math.max(spec.minPx, Math.round(value))) : spec.defaultPx;
}

/** The stored layout for a class, or its defaults. */
export function loadInspectorLayout(cls: Exclude<InspectorClass, "sheet">, store: LayoutStorage | null = storage()): InspectorLayout {
  const spec = INSPECTOR_SPECS[cls];
  const observe = readRecord(store).observe as Record<string, unknown> | undefined;
  const entry = observe && typeof observe === "object" ? (observe[cls] as Record<string, unknown> | undefined) : undefined;
  return {
    sizePx: clampSize(entry?.sizePx, spec),
    collapsed: entry?.collapsed === true,
  };
}

/** Persist one class's layout, keeping everything else in the record. */
export function saveInspectorLayout(cls: Exclude<InspectorClass, "sheet">, layout: InspectorLayout, store: LayoutStorage | null = storage()): void {
  try {
    const record = readRecord(store);
    const observe = record.observe && typeof record.observe === "object" ? (record.observe as Record<string, unknown>) : {};
    const spec = INSPECTOR_SPECS[cls];
    record.observe = { ...observe, [cls]: { sizePx: clampSize(layout.sizePx, spec), collapsed: layout.collapsed } };
    store?.setItem(LAYOUT_KEY, JSON.stringify(record));
  } catch {
    // Storage full or blocked: the layout lasts for this page only.
  }
}

/** The viewport is too small beside the inspector (only the width is changed by collapsing it). */
export function viewportTooNarrow(viewportWidth: number): boolean {
  return viewportWidth > 0 && viewportWidth < MIN_VIEWPORT.width;
}
