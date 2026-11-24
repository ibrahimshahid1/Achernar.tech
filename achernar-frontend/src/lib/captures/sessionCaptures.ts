/*
 * Captures from this browser session (plan 6.1.5): up to 50, newest first, in
 * sessionStorage, so a reload keeps them and a new tab starts empty. The
 * rig's archive is not browsable from here yet (planned).
 *
 * The Capture tab lists them; the alert feed raises "Capture warnings" from
 * their `metadata.warnings` (plan 4.7).
 */

import { create } from "zustand";
import type { CaptureResult } from "../../api/achernar";

export const SESSION_CAPTURES_KEY = "achernar.captures.v1";
export const SESSION_CAPTURES_MAX = 50;

export interface SessionCapture {
  /** `CaptureResult.id`. */
  id: string;
  /** When this page received the result (ms). */
  at: number;
  /** The exposure asked for, seconds. */
  requestedExposure: number | null;
  result: CaptureResult;
}

interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
}

function sessionStore(): StorageLike | null {
  try {
    return typeof sessionStorage === "undefined" ? null : sessionStorage;
  } catch {
    return null;
  }
}

function isCapture(value: unknown): value is SessionCapture {
  if (value === null || typeof value !== "object") return false;
  const v = value as Partial<SessionCapture>;
  return typeof v.id === "string" && typeof v.at === "number" && v.result !== null && typeof v.result === "object";
}

export function loadSessionCaptures(storage: StorageLike | null = sessionStore()): SessionCapture[] {
  try {
    const parsed: unknown = JSON.parse(storage?.getItem(SESSION_CAPTURES_KEY) ?? "[]");
    return Array.isArray(parsed) ? parsed.filter(isCapture).slice(0, SESSION_CAPTURES_MAX) : [];
  } catch {
    return [];
  }
}

interface SessionCapturesState {
  captures: readonly SessionCapture[];
  /** Adds a committed capture at the front; the oldest beyond 50 drop off. Re-recording an id replaces it. */
  record(result: CaptureResult, at: number, requestedExposure: number | null): void;
}

export function createSessionCapturesStore(storage: StorageLike | null = sessionStore()) {
  return create<SessionCapturesState>((set, get) => ({
    captures: loadSessionCaptures(storage),
    record(result, at, requestedExposure) {
      const entry: SessionCapture = { id: result.id, at, requestedExposure, result };
      const captures = [entry, ...get().captures.filter((c) => c.id !== result.id)].slice(0, SESSION_CAPTURES_MAX);
      set({ captures });
      try {
        storage?.setItem(SESSION_CAPTURES_KEY, JSON.stringify(captures));
      } catch {
        // Quota or blocked storage: the list lasts for this page only.
      }
    },
  }));
}

export const useSessionCaptures = createSessionCapturesStore();
