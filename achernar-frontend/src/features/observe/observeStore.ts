/*
 * Observe's display state, shared by the toolbar, the viewport, the Focus
 * tab and the keys (plan 6.1.2, 6.1.3, 5.7). Display-only: nothing here
 * reaches hardware. The viewport registers its zoom actions, because only it
 * knows the well and frame sizes.
 */

import { create } from "zustand";
import type { DisplayedFrame } from "./viewer/engine";
import type { StretchMode, StretchParams } from "@/lib/preview/stretch";

export type LoupeZoom = "fit" | 2 | 4;

/** Focus mode's loupe: Fit, and 200% / 400% centre zoom (plan 6.1.9). */
export const LOUPE_OPTIONS: ReadonlyArray<{ zoom: LoupeZoom; label: string }> = [
  { zoom: "fit", label: "Fit" },
  { zoom: 2, label: "200%" },
  { zoom: 4, label: "400%" },
];

export interface ViewerActions {
  fit(): void;
  actual(): void;
  zoomIn(): void;
  zoomOut(): void;
  /** Focus mode: Fit, or a 200% / 400% centre zoom (on the pinned point when there is one). */
  loupe(zoom: LoupeZoom): void;
  /** Download the displayed frame's original bytes; false when there is none. */
  save(): boolean;
  displayedFrame(): DisplayedFrame | null;
  boostParams(): StretchParams | null;
}

export interface ObserveUiState {
  stretch: StretchMode;
  manual: StretchParams;
  locked: StretchParams | null;
  radius: number | null;
  setRadius(radius: number): void;
  setManual(manual: StretchParams): void;
  lockBoost(params: StretchParams | null): void;
  resetStretch(): void;
  crosshair: boolean;
  grid: boolean;
  /** Wall ms the display was frozen; null while live. */
  frozenAt: number | null;
  /** The inspector Sheet is open (below 840 px), or the panel is expanded. */
  inspectorOpen: boolean;
  loupeZoom: LoupeZoom;
  /** Focus mode's pinned point, in image px. */
  pinned: { x: number; y: number } | null;
  viewer: ViewerActions | null;
  setStretch(stretch: StretchMode): void;
  toggleCrosshair(): void;
  toggleGrid(): void;
  toggleFreeze(now: number): void;
  unfreeze(): void;
  setInspectorOpen(open: boolean): void;
  setLoupeZoom(zoom: LoupeZoom): void;
  setPinned(point: { x: number; y: number } | null): void;
  registerViewer(actions: ViewerActions | null): void;
}

export const useObserveStore = create<ObserveUiState>((set) => ({
  stretch: "off",
  manual: { black: 0, mid: 0.5, white: 1 },
  locked: null,
  radius: null,
  setRadius: (radius) => set({ radius }),
  setManual: (manual) => set({ manual }),
  lockBoost: (locked) => set({ locked }),
  resetStretch: () => set({ stretch: "off", locked: null, manual: { black: 0, mid: 0.5, white: 1 } }),
  crosshair: false,
  grid: false,
  frozenAt: null,
  inspectorOpen: true,
  loupeZoom: "fit",
  pinned: null,
  viewer: null,
  setStretch: (stretch) => set({ stretch, locked: null }),
  toggleCrosshair: () => set((s) => ({ crosshair: !s.crosshair })),
  toggleGrid: () => set((s) => ({ grid: !s.grid })),
  toggleFreeze: (now) => set((s) => ({ frozenAt: s.frozenAt === null ? now : null })),
  unfreeze: () => set({ frozenAt: null }),
  setInspectorOpen: (inspectorOpen) => set({ inspectorOpen }),
  setLoupeZoom: (loupeZoom) => set({ loupeZoom }),
  setPinned: (pinned) => set({ pinned }),
  registerViewer: (viewer) => set({ viewer }),
}));

/** S: Off → Boost → Manual → Off. */
export function nextStretch(stretch: StretchMode): StretchMode {
  return stretch === "off" ? "boost" : stretch === "boost" ? "manual" : "off";
}
