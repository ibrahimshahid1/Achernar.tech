/*
 * Shell UI state: which overlay is open, the live-region announcements, the
 * Night double-press window and short notices (plan 3.4, 4.7, 5.4, 5.7).
 *
 * Overlays are Radix portals (Dialog, Sheet, Popover), never the HTML
 * `popover` attribute or `showModal()`: those render in the top layer, above
 * the Night guard (plan 1.3, 3.4).
 */

import { create } from "zustand";
import { usePrefs } from "@/lib/theme/prefs";

// ── Overlays ─────────────────────────────────────────────────────────────

export type ShellOverlay = "palette" | "estop" | "help" | "alerts" | "nav" | "more";

interface ShellUiState {
  overlay: ShellOverlay | null;
  open(overlay: ShellOverlay): void;
  close(overlay?: ShellOverlay): void;
  toggle(overlay: ShellOverlay): void;
}

export const useShellUi = create<ShellUiState>((set, get) => ({
  overlay: null,
  open: (overlay) => set({ overlay }),
  close: (overlay) => {
    if (overlay === undefined || get().overlay === overlay) set({ overlay: null });
  },
  toggle: (overlay) => set({ overlay: get().overlay === overlay ? null : overlay }),
}));

/** Binds one overlay to a Radix `open` / `onOpenChange` pair. */
export function useOverlay(overlay: ShellOverlay): { open: boolean; onOpenChange: (open: boolean) => void } {
  const isOpen = useShellUi((s) => s.overlay === overlay);
  return {
    open: isOpen,
    onOpenChange: (open) => (open ? useShellUi.getState().open(overlay) : useShellUi.getState().close(overlay)),
  };
}

// ── Live regions (plan 4.7) ──────────────────────────────────────────────

export interface Announcement {
  text: string;
  /** Changes on every announcement, so the same words are read again. */
  seq: number;
}

interface AnnouncerState {
  polite: Announcement | null;
  assertive: Announcement | null;
}

export const useAnnouncer = create<AnnouncerState>(() => ({ polite: null, assertive: null }));

let announcementSeq = 0;

/** Polite: state changes. Assertive is reserved for new Serious and Critical alerts. */
export function announce(text: string, politeness: "polite" | "assertive" = "polite"): void {
  const trimmed = text.trim();
  if (!trimmed) return;
  announcementSeq += 1;
  useAnnouncer.setState({ [politeness]: { text: trimmed, seq: announcementSeq } });
}

// ── Notices (one line under the header, outside every boundary) ─────────

export interface ShellNotice {
  id: string;
  text: string;
  /** Epoch ms after which it is no longer shown. */
  until: number;
}

interface NoticeState {
  notice: ShellNotice | null;
  show(notice: ShellNotice): void;
  dismiss(id?: string): void;
}

export const useNotices = create<NoticeState>((set, get) => ({
  notice: null,
  show: (notice) => set({ notice }),
  dismiss: (id) => {
    if (id === undefined || get().notice?.id === id) set({ notice: null });
  },
}));

// ── Night: enter, and leave on a second press within 3 s (plan 3.4, 5.7) ─

export const NIGHT_LEAVE_WINDOW_MS = 3000;
export const NIGHT_LEAVE_HINT = "Press again to leave Night";

export type NightPressOutcome = "entered" | "armed" | "left";

/**
 * One press of Shift+N or the Night toggle. Outside Night it enters and opens
 * the 3 s window; inside the window it leaves; otherwise the first press only
 * arms the window and shows "Press again to leave Night". Pure.
 */
export function nightPress(inNight: boolean, armedUntil: number, now: number): { outcome: NightPressOutcome; armedUntil: number } {
  if (!inNight) return { outcome: "entered", armedUntil: now + NIGHT_LEAVE_WINDOW_MS };
  if (now <= armedUntil) return { outcome: "left", armedUntil: 0 };
  return { outcome: "armed", armedUntil: now + NIGHT_LEAVE_WINDOW_MS };
}

let nightArmedUntil = 0;

/** Shift+N and the Night toggle. Returns what happened. */
export function pressNight(now: number = Date.now()): NightPressOutcome {
  const prefs = usePrefs.getState();
  const result = nightPress(prefs.theme === "night", nightArmedUntil, now);
  nightArmedUntil = result.armedUntil;
  switch (result.outcome) {
    case "entered":
      prefs.enterNight();
      announce("Night on");
      break;
    case "armed":
      useNotices.getState().show({ id: "night-leave", text: NIGHT_LEAVE_HINT, until: result.armedUntil });
      announce(NIGHT_LEAVE_HINT);
      break;
    case "left":
      prefs.leaveNight();
      useNotices.getState().dismiss("night-leave");
      announce("Night off");
      break;
  }
  return result.outcome;
}

/** Leaving Night from an explicit choice (theme menu, [Leave Night]): no second press needed. */
export function leaveNightNow(): void {
  nightArmedUntil = 0;
  useNotices.getState().dismiss("night-leave");
  if (usePrefs.getState().theme !== "night") return;
  usePrefs.getState().leaveNight();
  announce("Night off");
}

/** The blind reset (plan 3.4): back to 40% from a long press or the palette. */
export function resetNightDimmer(): void {
  usePrefs.getState().resetDimmer();
  announce("Night dimmer reset to 40%");
}

/** Test seam: forget the armed window. */
export function resetNightPressForTests(): void {
  nightArmedUntil = 0;
}
