/*
 * Whether the primary pointer is coarse (touch). Status bar items are not
 * interactive on coarse pointers (plan 5.5): their 32 px cannot meet the
 * 44 px target rule.
 */

import { useSyncExternalStore } from "react";

const QUERY = "(pointer: coarse)";

function list(): MediaQueryList | null {
  return typeof window !== "undefined" && typeof window.matchMedia === "function" ? window.matchMedia(QUERY) : null;
}

function subscribe(onChange: () => void): () => void {
  const mql = list();
  if (!mql) return () => {};
  mql.addEventListener("change", onChange);
  return () => mql.removeEventListener("change", onChange);
}

export function useCoarsePointer(): boolean {
  return useSyncExternalStore(subscribe, () => list()?.matches ?? false, () => false);
}
