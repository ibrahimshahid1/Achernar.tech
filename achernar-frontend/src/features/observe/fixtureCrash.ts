/*
 * Scenario S15 (plan 9.2): the viewer throws during render. Test builds only:
 * honoured when VITE_ENABLE_LAB is "true" and the page URL has
 * ?__crash=viewer. The probe keeps throwing until its pane boundary has
 * caught the error (React retries a failed render once, so throwing once
 * would recover silently); [Reload pane] then remounts a working viewer.
 */

export class FixtureCrash extends Error {
  constructor(pane: string) {
    super(`Fixture: the ${pane} was asked to crash (?__crash=${pane})`);
    this.name = "FixtureCrash";
  }
}

const caught = new Set<string>();

export function fixtureCrashArmed(pane: string): boolean {
  if (import.meta.env.VITE_ENABLE_LAB !== "true" || typeof window === "undefined") return false;
  return !caught.has(pane) && new URLSearchParams(window.location.search).get("__crash") === pane;
}

/** Called by the boundary that caught it. */
export function noteFixtureCrash(error: unknown, pane: string): void {
  if (error instanceof FixtureCrash) caught.add(pane);
}
