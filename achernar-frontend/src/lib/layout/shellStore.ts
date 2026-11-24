/*
 * Shell layout state that workspaces set and the shell reads (plan 5.3, 6.1.2).
 *
 * Immersive is a CSS layout state, never element fullscreen: the header,
 * navigation, inspector, bottom panel and status bar hide, and the shell
 * floats Stop at 48 px when a motion device is connected. Observe sets it
 * (the Immersive button, or the compact-height class); the shell renders it.
 */

import { create } from "zustand";

interface ShellState {
  /** Observe asked for the immersive layout. */
  immersive: boolean;
  setImmersive(immersive: boolean): void;
}

export const useShellStore = create<ShellState>((set) => ({
  immersive: false,
  setImmersive: (immersive) => set({ immersive }),
}));
