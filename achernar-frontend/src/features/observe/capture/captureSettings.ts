/*
 * The Capture tab's own settings (plan 6.1.5). The exposure is an operator
 * choice, not hardware state, so it lives here for the page session and
 * survives switching inspector tabs. 1 s is CameraControls' default.
 */

import { create } from "zustand";

export const DEFAULT_EXPOSURE_S = 1;

interface CaptureSettingsState {
  exposure: number;
  setExposure(exposure: number): void;
}

export const useCaptureSettings = create<CaptureSettingsState>((set) => ({
  exposure: DEFAULT_EXPOSURE_S,
  setExposure: (exposure) => set({ exposure }),
}));
