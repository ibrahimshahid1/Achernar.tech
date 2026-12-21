/*
 * Observe's keys (plan 5.7). The viewport keys act on the focused viewport;
 * I and [ ] on the Observe page. The shell owns the global keys. Every key
 * here is a character key, so none fires in an editable element or with
 * Settings › Keyboard › Character-key shortcuts off, and none takes a
 * modifier (Ctrl/Cmd chords belong to the shell).
 */

import { isEditableTarget, shortcuts } from "@/lib/keyboard/shortcuts";

export type ViewportKey = "fit" | "actual" | "step-in" | "step-out" | "freeze" | "stretch" | "crosshair";
export type PageKey = "inspector" | "previous-tab" | "next-tab";

export const VIEWPORT_KEYSHORTCUTS = "F 1 + - Space S X";
export const PAGE_KEYSHORTCUTS = "I [ ]";

interface KeyLike {
  key: string;
  ctrlKey: boolean;
  metaKey: boolean;
  altKey: boolean;
  shiftKey?: boolean;
  target: EventTarget | null;
  repeat?: boolean;
}

/** The shell's guard (lib/keyboard): editable elements and open listboxes or comboboxes. */
export { isEditableTarget };

/**
 * A character key Observe may act on. While the shell holds the first key of
 * a chord (G then I goes to Intelligence), the second key is the shell's, so
 * `I` must not also toggle the inspector.
 */
function guard(event: KeyLike, enabled: boolean): boolean {
  return enabled && !event.ctrlKey && !event.metaKey && !event.altKey && !isEditableTarget(event.target)
    && shortcuts.pendingChord() === null;
}

export function viewportKey(event: KeyLike, characterShortcuts: boolean): ViewportKey | null {
  if (!guard(event, characterShortcuts)) return null;
  switch (event.key) {
    case "f":
    case "F":
      return "fit";
    case "1":
      return "actual";
    case "+":
    case "=":
      return "step-in";
    case "-":
    case "−":
    case "_":
      return "step-out";
    case " ":
      return event.repeat ? null : "freeze";
    case "s":
    case "S":
      return "stretch";
    case "x":
    case "X":
      return "crosshair";
    default:
      return null;
  }
}

export function pageKey(event: KeyLike, characterShortcuts: boolean): PageKey | null {
  if (!guard(event, characterShortcuts)) return null;
  switch (event.key) {
    case "i":
    case "I":
      return "inspector";
    case "[":
      return "previous-tab";
    case "]":
      return "next-tab";
    default:
      return null;
  }
}

export function focusJogSteps(event: KeyLike, characterShortcuts: boolean): number | null {
  if (!guard(event, characterShortcuts) || event.repeat) return null;
  const step = event.shiftKey ? 100 : 10;
  switch (event.key.toLowerCase()) {
    case "j": return -step;
    case "k": return step;
    default: return null;
  }
}
