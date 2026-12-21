/*
 * Display and input preferences (redesign plan 3.13, 5.7, 6.0).
 *
 * One zustand store persisted under localStorage["achernar.prefs.v1"], the
 * key index.html's no-flash bootstrap reads before any CSS loads. Every
 * storage access is in try/catch: a private window or blocked storage falls
 * back to the defaults and the app still works.
 *
 * `applyPrefs` writes the document state (data-theme, data-density,
 * --night-level, the theme-color meta) exactly as the bootstrap does, so a
 * reload paints what the running page showed.
 */

import { create } from "zustand";

export const PREFS_KEY = "achernar.prefs.v1";

export type ThemePref = "graphite" | "daylight" | "night" | "system";
export type DayTheme = Exclude<ThemePref, "night">;
export type Density = "compact" | "regular";
export type ResolvedTheme = "graphite" | "daylight" | "night";

export const NIGHT_LEVEL_MIN = 0.05;
export const NIGHT_LEVEL_MAX = 1;
export const NIGHT_LEVEL_STEP = 0.05;
/** The dimmer's default and its blind reset (plan 3.4). */
export const NIGHT_LEVEL_DEFAULT = 0.4;

export interface Prefs {
  theme: ThemePref;
  /** The last non-Night theme: where leaving Night returns. */
  dayTheme: DayTheme;
  nightLevel: number;
  density: Density;
  /** Settings › Keyboard › Character-key shortcuts (plan 5.7). Modifier chords and Esc ignore it. */
  characterShortcuts: boolean;
  /** The first Night use showed the calibration line (plan 3.4). */
  nightCalibrated: boolean;
  keepScreenAwake: boolean;
  timeFormat: "both" | "local";
  coordinateFormat: "sexagesimal" | "decimal";
  criticalVibration: boolean;
  /** Null keeps the saved Night dimmer in force even during a Critical alert. */
  criticalNightFloor: number | null;
  rawInspectors: boolean;
  /** Sidebar collapsed to its 48 px rail (large class only). */
  sidebarCollapsed: boolean;
  /** The last workspace route, for `/` (plan 5.2). */
  lastWorkspace: string | null;
}

export const DEFAULT_PREFS: Readonly<Prefs> = {
  theme: "graphite",
  dayTheme: "graphite",
  nightLevel: NIGHT_LEVEL_DEFAULT,
  density: "regular",
  characterShortcuts: true,
  nightCalibrated: false,
  keepScreenAwake: true,
  timeFormat: "both",
  coordinateFormat: "sexagesimal",
  criticalVibration: false,
  criticalNightFloor: null,
  rawInspectors: false,
  sidebarCollapsed: false,
  lastWorkspace: null,
};

const THEMES: readonly ThemePref[] = ["graphite", "daylight", "night", "system"];

/** Rounds to the dimmer's 5% steps and clamps to its range. */
export function clampNightLevel(value: number): number {
  if (!Number.isFinite(value)) return NIGHT_LEVEL_DEFAULT;
  const stepped = Math.round(value / NIGHT_LEVEL_STEP) * NIGHT_LEVEL_STEP;
  return Math.min(NIGHT_LEVEL_MAX, Math.max(NIGHT_LEVEL_MIN, Number(stepped.toFixed(2))));
}

/** Parses stored JSON into prefs, keeping only valid fields. */
export function parsePrefs(raw: unknown): Prefs {
  const p = raw !== null && typeof raw === "object" ? (raw as Record<string, unknown>) : {};
  const theme = THEMES.includes(p.theme as ThemePref) ? (p.theme as ThemePref) : DEFAULT_PREFS.theme;
  const dayTheme = p.dayTheme === "graphite" || p.dayTheme === "daylight" || p.dayTheme === "system"
    ? p.dayTheme
    : theme === "night" ? DEFAULT_PREFS.dayTheme : (theme as DayTheme);
  return {
    theme,
    dayTheme,
    nightLevel: typeof p.nightLevel === "number" && p.nightLevel >= NIGHT_LEVEL_MIN && p.nightLevel <= NIGHT_LEVEL_MAX
      ? p.nightLevel
      : DEFAULT_PREFS.nightLevel,
    density: p.density === "compact" ? "compact" : "regular",
    characterShortcuts: typeof p.characterShortcuts === "boolean" ? p.characterShortcuts : DEFAULT_PREFS.characterShortcuts,
    nightCalibrated: p.nightCalibrated === true,
    keepScreenAwake: p.keepScreenAwake !== false,
    timeFormat: p.timeFormat === "local" ? "local" : "both",
    coordinateFormat: p.coordinateFormat === "decimal" ? "decimal" : "sexagesimal",
    criticalVibration: p.criticalVibration === true,
    criticalNightFloor: typeof p.criticalNightFloor === "number" && p.criticalNightFloor >= NIGHT_LEVEL_MIN && p.criticalNightFloor <= NIGHT_LEVEL_MAX
      ? p.criticalNightFloor : null,
    rawInspectors: p.rawInspectors === true,
    sidebarCollapsed: p.sidebarCollapsed === true,
    lastWorkspace: typeof p.lastWorkspace === "string" && p.lastWorkspace.startsWith("/") ? p.lastWorkspace : null,
  };
}

export interface PrefsStorage {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
}

function defaultStorage(): PrefsStorage | null {
  try {
    return typeof localStorage === "undefined" ? null : localStorage;
  } catch {
    return null;
  }
}

export function loadPrefs(storage: PrefsStorage | null = defaultStorage()): Prefs {
  try {
    return parsePrefs(JSON.parse(storage?.getItem(PREFS_KEY) ?? "{}"));
  } catch {
    return { ...DEFAULT_PREFS };
  }
}

export function savePrefs(prefs: Prefs, storage: PrefsStorage | null = defaultStorage()): void {
  try {
    storage?.setItem(PREFS_KEY, JSON.stringify(prefs));
  } catch {
    // Storage full or blocked: the preference lasts for this page only.
  }
}

function prefersLight(): boolean {
  try {
    return typeof matchMedia === "function" && matchMedia("(prefers-color-scheme: light)").matches;
  } catch {
    return false;
  }
}

/** `system` follows the OS between Graphite and Daylight, never Night. */
export function resolveTheme(theme: ThemePref, light: boolean = prefersLight()): ResolvedTheme {
  if (theme === "system") return light ? "daylight" : "graphite";
  return theme;
}

const THEME_COLOR: Readonly<Record<ResolvedTheme, string>> = {
  graphite: "#0D0E11",
  daylight: "#EEF0F3",
  night: "#000000",
};

/** Writes the document state the no-flash bootstrap also writes (plan 3.13). */
export function applyPrefs(prefs: Prefs, doc: Document | undefined = typeof document === "undefined" ? undefined : document): void {
  if (!doc) return;
  const root = doc.documentElement;
  const theme = resolveTheme(prefs.theme);
  root.dataset.theme = theme;
  root.dataset.density = prefs.density;
  root.style.setProperty("--night-level", String(prefs.nightLevel));
  doc.querySelector('meta[name="theme-color"]')?.setAttribute("content", THEME_COLOR[theme]);
}

export interface PrefsStore extends Prefs {
  /** Merge and persist. */
  set(patch: Partial<Prefs>): void;
  setTheme(theme: ThemePref): void;
  /** Enter Night, remembering the day theme. Never automatic (plan 3.4). */
  enterNight(): void;
  /** Leave Night for the remembered day theme. */
  leaveNight(): void;
  setNightLevel(level: number): void;
  /** The blind reset: back to 40% (long press on the Night toggle, or the palette). */
  resetDimmer(): void;
}

/** The persisted fields of a store state. */
export function pickPrefs(state: Prefs): Prefs {
  return {
    theme: state.theme,
    dayTheme: state.dayTheme,
    nightLevel: state.nightLevel,
    density: state.density,
    characterShortcuts: state.characterShortcuts,
    nightCalibrated: state.nightCalibrated,
    keepScreenAwake: state.keepScreenAwake,
    timeFormat: state.timeFormat,
    coordinateFormat: state.coordinateFormat,
    criticalVibration: state.criticalVibration,
    criticalNightFloor: state.criticalNightFloor,
    rawInspectors: state.rawInspectors,
    sidebarCollapsed: state.sidebarCollapsed,
    lastWorkspace: state.lastWorkspace,
  };
}

export function createPrefsStore(storage: PrefsStorage | null = defaultStorage(), doc?: Document) {
  return create<PrefsStore>((setState, get) => {
    const commit = (patch: Partial<Prefs>) => {
      setState(patch);
      const prefs = pickPrefs(get());
      savePrefs(prefs, storage);
      applyPrefs(prefs, doc ?? (typeof document === "undefined" ? undefined : document));
    };
    return {
      ...loadPrefs(storage),
      set: (patch) => commit(patch),
      setTheme: (theme) => commit(theme === "night" ? { theme } : { theme, dayTheme: theme }),
      enterNight: () => {
        const { theme } = get();
        if (theme === "night") return;
        commit({ theme: "night", dayTheme: theme });
      },
      leaveNight: () => {
        if (get().theme !== "night") return;
        commit({ theme: get().dayTheme });
      },
      setNightLevel: (level) => commit({ nightLevel: clampNightLevel(level) }),
      resetDimmer: () => commit({ nightLevel: NIGHT_LEVEL_DEFAULT }),
    };
  });
}

/** The app's preferences. */
export const usePrefs = createPrefsStore();

/** The resolved theme for a prefs value (`system` resolved against the OS now). */
export function useResolvedTheme(): ResolvedTheme {
  return resolveTheme(usePrefs((p) => p.theme));
}
