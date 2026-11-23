/*
 * Theme tokens for canvas and WebGL code (redesign plan 3.13).
 *
 * Canvas cannot read CSS classes or oklch(), so chart code reads the computed
 * `--ac-*` hex values from the element it draws in. That element is a well:
 * in Daylight a well carries data-theme="graphite", so reading from it (not
 * from <html>) resolves the Graphite set there. `version` bumps whenever a
 * data-theme change alters what the element resolves to; uPlot redraws on a
 * bump and recreates when Night is entered or left (TimeSeries).
 *
 * One MutationObserver on <html> watches `data-theme` on <html> and every
 * descendant (the element's own attribute and any Lab scope in between). A
 * layout effect also re-checks after each render, so a data-theme that React
 * itself just changed is picked up before paint.
 */

import { useCallback, useLayoutEffect, useState, type RefObject } from "react";
import { SEVERITIES, type Severity } from "@/lib/status/vocabulary";

export const THEME_NAMES = ["graphite", "night", "daylight"] as const;
export type ThemeName = (typeof THEME_NAMES)[number];

export function isThemeName(value: unknown): value is ThemeName {
  return typeof value === "string" && (THEME_NAMES as readonly string[]).includes(value);
}

/** Wells stay dark: Daylight wells use the Graphite set (plan 3.13). */
export function wellThemeFor(theme: ThemeName): ThemeName {
  return theme === "daylight" ? "graphite" : theme;
}

function themeOf(el: Element | null): ThemeName | null {
  const scope = el?.closest("[data-theme]");
  const value = scope?.getAttribute("data-theme");
  return isThemeName(value) ? value : null;
}

/** The theme an element renders in: its own or nearest ancestor data-theme, else Graphite (the default). */
export function resolveTheme(el: Element | null): ThemeName {
  return themeOf(el) ?? "graphite";
}

/** The theme around an element, ignoring its own data-theme. A well uses this to pick its own. */
export function resolveAmbientTheme(el: Element | null): ThemeName {
  return themeOf(el?.parentElement ?? null) ?? "graphite";
}

export interface ThemeTokens {
  viewport: string;
  plot: string;
  wellFg: string;
  wellFgMuted: string;
  wellPlate: string;
  vizGrid: string;
  vizAxis: string;
  vizCursor: string;
  /** Categorical series slots 1–8, in their fixed order (plan 3.5). Index 0 is slot 1. */
  viz: readonly string[];
  status: Readonly<Record<Severity, string>>;
  fg: string;
  fgSecondary: string;
  fgTertiary: string;
  border: string;
  borderStrong: string;
  /** `--text-xs` in px: 11 px, 12 px in Night (the canvas tick size). */
  textXsPx: number;
  /** `--font-mono`, the canvas font family for ticks. */
  fontMono: string;
}

const VIZ_SLOTS = [1, 2, 3, 4, 5, 6, 7, 8] as const;

/** Reads the current tokens from `el`'s computed style. Missing tokens read as "". */
export function readThemeTokens(el: Element): ThemeTokens {
  const style = getComputedStyle(el);
  const v = (name: string) => style.getPropertyValue(name).trim();
  const status = {} as Record<Severity, string>;
  for (const level of SEVERITIES) status[level] = v(`--ac-status-${level}`);
  const textXs = Number.parseFloat(v("--text-xs"));
  return {
    viewport: v("--ac-viewport"),
    plot: v("--ac-plot"),
    wellFg: v("--ac-well-fg"),
    wellFgMuted: v("--ac-well-fg-muted"),
    wellPlate: v("--ac-well-plate"),
    vizGrid: v("--ac-viz-grid"),
    vizAxis: v("--ac-viz-axis"),
    vizCursor: v("--ac-viz-cursor"),
    viz: VIZ_SLOTS.map((slot) => v(`--ac-viz-${slot}`)),
    status,
    fg: v("--ac-fg"),
    fgSecondary: v("--ac-fg-secondary"),
    fgTertiary: v("--ac-fg-tertiary"),
    border: v("--ac-border"),
    borderStrong: v("--ac-border-strong"),
    textXsPx: Number.isFinite(textXs) && textXs > 0 ? textXs : 11,
    fontMono: v("--font-mono") || "monospace",
  };
}

export function tokensEqual(a: ThemeTokens, b: ThemeTokens): boolean {
  return (
    a.viewport === b.viewport && a.plot === b.plot && a.wellFg === b.wellFg &&
    a.wellFgMuted === b.wellFgMuted && a.wellPlate === b.wellPlate && a.vizGrid === b.vizGrid &&
    a.vizAxis === b.vizAxis && a.vizCursor === b.vizCursor && a.fg === b.fg &&
    a.fgSecondary === b.fgSecondary && a.fgTertiary === b.fgTertiary && a.border === b.border &&
    a.borderStrong === b.borderStrong && a.textXsPx === b.textXsPx && a.fontMono === b.fontMono &&
    a.viz.every((c, i) => c === b.viz[i]) && SEVERITIES.every((l) => a.status[l] === b.status[l])
  );
}

/* One shared observer for every subscriber. */
const listeners = new Set<() => void>();
let observer: MutationObserver | null = null;

/** Calls `listener` after any data-theme change in the document. Returns the unsubscribe. */
export function subscribeThemeChanges(listener: () => void): () => void {
  listeners.add(listener);
  if (!observer && typeof MutationObserver !== "undefined" && typeof document !== "undefined") {
    observer = new MutationObserver(() => {
      for (const l of [...listeners]) l();
    });
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"], subtree: true });
  }
  return () => {
    listeners.delete(listener);
    if (listeners.size === 0 && observer) {
      observer.disconnect();
      observer = null;
    }
  };
}

export interface ThemeTokenState {
  /** `null` until the element has mounted and been read. */
  tokens: ThemeTokens | null;
  /** The theme the element resolves to; `null` until mounted. */
  theme: ThemeName | null;
  /** Bumps on every change of `tokens` or `theme`. 0 before the first read. */
  version: number;
}

const INITIAL: ThemeTokenState = { tokens: null, theme: null, version: 0 };

/** Current tokens for the element behind `ref` (a well), plus a version that bumps on change. */
export function useThemeTokens(ref: RefObject<Element | null>): ThemeTokenState {
  const [state, setState] = useState<ThemeTokenState>(INITIAL);

  const refresh = useCallback(() => {
    const el = ref.current;
    if (!el) return;
    const tokens = readThemeTokens(el);
    const theme = resolveTheme(el);
    setState((prev) =>
      prev.tokens && prev.theme === theme && tokensEqual(prev.tokens, tokens)
        ? prev
        : { tokens, theme, version: prev.version + 1 },
    );
  }, [ref]);

  useLayoutEffect(() => subscribeThemeChanges(refresh), [refresh]);

  // After every render: catch a data-theme that React itself just changed on
  // the element or an ancestor. Reading closest() is cheap; tokens are only
  // re-read when the resolved theme differs.
  useLayoutEffect(() => {
    const el = ref.current;
    if (el && (state.tokens === null || resolveTheme(el) !== state.theme)) refresh();
  });

  return state;
}

/**
 * The theme around the element behind `ref`, ignoring its own data-theme.
 * `null` until mounted. A well renders data-theme={wellThemeFor(ambient)}.
 */
export function useAmbientTheme(ref: RefObject<Element | null>): ThemeName | null {
  const [theme, setTheme] = useState<ThemeName | null>(null);
  const refresh = useCallback(() => {
    const el = ref.current;
    if (el) setTheme(resolveAmbientTheme(el));
  }, [ref]);
  useLayoutEffect(() => subscribeThemeChanges(refresh), [refresh]);
  useLayoutEffect(() => {
    const el = ref.current;
    if (el && resolveAmbientTheme(el) !== theme) refresh();
  });
  return theme;
}
