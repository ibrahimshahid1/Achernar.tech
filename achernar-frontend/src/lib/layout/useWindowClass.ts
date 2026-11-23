import { useSyncExternalStore } from "react";

/*
 * Window classes (redesign plan 5.3 and D16). One hook drives every JS layout
 * decision, and it switches at the same pixels as the CSS: 600, 840 and
 * 1200 px wide are Tailwind's sm, md and lg in theme.css, and the queries use
 * the same range syntax Tailwind v4 emits, so JS and CSS never disagree at a
 * boundary. Compact height (under 480 px tall, phone landscape) is a separate
 * axis: it can combine with any width class.
 *
 *   width        class      navigation (plan 5.3)
 *   < 600        compact    bottom nav
 *   600 – 839    medium     56 px rail
 *   840 – 1199   expanded   56 px rail
 *   >= 1200      large      shadcn Sidebar (224 px, collapsible to 48 px)
 *
 * Extra-large (1600 px) changes only pane widths, which CSS handles with xl:.
 * Density follows the pointer, not the window, and lives in CSS (--control-h).
 */

export type WidthClass = "compact" | "medium" | "expanded" | "large";

export interface WindowClass {
  readonly width: WidthClass;
  /** Under 480 px tall: Observe goes immersive, other workspaces use the phone layout. */
  readonly compactHeight: boolean;
}

export const WINDOW_CLASS_QUERIES = {
  medium: "(width >= 600px)",
  expanded: "(width >= 840px)",
  large: "(width >= 1200px)",
  compactHeight: "(height < 480px)",
} as const;

type QueryName = keyof typeof WINDOW_CLASS_QUERIES;
const QUERY_NAMES = Object.keys(WINDOW_CLASS_QUERIES) as QueryName[];

/** Anything shaped like window.matchMedia, so callers and tests can pass their own. */
export type MatchMediaLike = (query: string) => { readonly matches: boolean };

// One frozen object per combination. Snapshots then compare equal by identity,
// so useSyncExternalStore re-renders only when the class itself changes, not
// on every resize event inside a class.
const CLASSES = new Map<string, WindowClass>();
for (const width of ["compact", "medium", "expanded", "large"] as const) {
  for (const compactHeight of [false, true]) {
    CLASSES.set(`${width}:${compactHeight}`, Object.freeze({ width, compactHeight }));
  }
}

function classOf(width: WidthClass, compactHeight: boolean): WindowClass {
  return CLASSES.get(`${width}:${compactHeight}`)!;
}

/**
 * What a server render, or an environment without matchMedia, gets: the
 * Large class, matching the CSS, which is written desktop-first and narrows
 * with the same breakpoints once the client knows its size.
 */
export const FALLBACK_WINDOW_CLASS: WindowClass = classOf("large", false);

function classify(matches: (name: QueryName) => boolean): WindowClass {
  const width: WidthClass = matches("large")
    ? "large"
    : matches("expanded")
      ? "expanded"
      : matches("medium")
        ? "medium"
        : "compact";
  return classOf(width, matches("compactHeight"));
}

function windowMatchMedia(): MatchMediaLike | undefined {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") return undefined;
  return (query) => window.matchMedia(query);
}

/** Reads the window class once, outside React. Without matchMedia it returns the fallback. */
export function readWindowClass(matchMedia: MatchMediaLike | undefined = windowMatchMedia()): WindowClass {
  if (!matchMedia) return FALLBACK_WINDOW_CLASS;
  return classify((name) => matchMedia(WINDOW_CLASS_QUERIES[name]).matches);
}

// The hook keeps one MediaQueryList per query and rebuilds them only if
// window.matchMedia itself is replaced (tests install fakes).
let cached: { source: Window["matchMedia"]; lists: Record<QueryName, MediaQueryList> } | null = null;

function windowQueryLists(): Record<QueryName, MediaQueryList> | null {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") return null;
  if (cached?.source !== window.matchMedia) {
    const lists = {} as Record<QueryName, MediaQueryList>;
    for (const name of QUERY_NAMES) lists[name] = window.matchMedia(WINDOW_CLASS_QUERIES[name]);
    cached = { source: window.matchMedia, lists };
  }
  return cached.lists;
}

function subscribe(onChange: () => void): () => void {
  const lists = windowQueryLists();
  if (!lists) return () => {};
  for (const name of QUERY_NAMES) lists[name].addEventListener("change", onChange);
  return () => {
    for (const name of QUERY_NAMES) lists[name].removeEventListener("change", onChange);
  };
}

function getSnapshot(): WindowClass {
  const lists = windowQueryLists();
  return lists ? classify((name) => lists[name].matches) : FALLBACK_WINDOW_CLASS;
}

function getServerSnapshot(): WindowClass {
  return FALLBACK_WINDOW_CLASS;
}

/**
 * The current window class, updated through matchMedia listeners (no resize
 * polling). The first client render already has the real class, so nothing
 * flashes; server rendering and hydration use FALLBACK_WINDOW_CLASS.
 */
export function useWindowClass(): WindowClass {
  return useSyncExternalStore(subscribe, getSnapshot, getServerSnapshot);
}
