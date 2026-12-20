/*
 * What the viewport HUD and the toolbar read from the viewer engine (plan
 * 6.1.2 step 6): published at 4 Hz or less, never per frame.
 */

import { create } from "zustand";
import type { RendererKind } from "@/lib/preview/renderer";

export interface CursorReadout {
  /** Image px. */
  x: number;
  y: number;
  /** 8-bit display values of the displayed frame; null when unreadable. */
  rgb: readonly [number, number, number] | null;
}

export interface ViewerHud {
  /** Device zoom (image px → device px); null before the first frame. */
  zoom: number | null;
  fit: boolean;
  cursor: CursorReadout | null;
  pinnedRgb: CursorReadout["rgb"];
  renderer: RendererKind | null;
  /** Boost's last sample: "ok", "no-range", or null before one (or with Boost off). */
  boost: "ok" | "no-range" | null;
  hasImage: boolean;
  /** The displayed frame's source timestamp and arrival, epoch ms. */
  frameTimestampMs: number | null;
  frameReceivedAt: number | null;
  imageWidth: number | null;
  imageHeight: number | null;
}

export const EMPTY_HUD: Readonly<ViewerHud> = {
  zoom: null,
  fit: true,
  cursor: null,
  pinnedRgb: null,
  renderer: null,
  boost: null,
  hasImage: false,
  frameTimestampMs: null,
  frameReceivedAt: null,
  imageWidth: null,
  imageHeight: null,
};

export const useViewerHud = create<ViewerHud>(() => ({ ...EMPTY_HUD }));

/** "x, y · RGB r g b (display)", or "—" off the frame. */
export function formatCursor(cursor: CursorReadout | null): string {
  if (!cursor) return "—";
  const rgb = cursor.rgb ? `RGB ${cursor.rgb[0]} ${cursor.rgb[1]} ${cursor.rgb[2]}` : "RGB — — —";
  return `${cursor.x}, ${cursor.y} · ${rgb} (display)`;
}
