// @vitest-environment jsdom
import { beforeEach, describe, expect, it } from "vitest";
import {
  applyPrefs,
  clampNightLevel,
  createPrefsStore,
  DEFAULT_PREFS,
  loadPrefs,
  parsePrefs,
  PREFS_KEY,
  resolveTheme,
  type PrefsStorage,
} from "./prefs";

function memoryStorage(initial: Record<string, string> = {}): PrefsStorage & { data: Record<string, string> } {
  const data = { ...initial };
  return { data, getItem: (k) => data[k] ?? null, setItem: (k, v) => { data[k] = v; } };
}

beforeEach(() => {
  document.documentElement.removeAttribute("data-theme");
  document.documentElement.removeAttribute("data-density");
  document.head.innerHTML = '<meta name="theme-color" content="#0D0E11">';
});

describe("parsePrefs", () => {
  it("falls back to Graphite and 40% for anything unreadable", () => {
    expect(parsePrefs(null)).toEqual(DEFAULT_PREFS);
    expect(parsePrefs({ theme: "amber", nightLevel: 2, density: "huge" })).toEqual(DEFAULT_PREFS);
  });

  it("keeps the fields the no-flash bootstrap reads", () => {
    const p = parsePrefs({ theme: "night", nightLevel: 0.25, density: "compact", dayTheme: "daylight" });
    expect(p).toMatchObject({ theme: "night", nightLevel: 0.25, density: "compact", dayTheme: "daylight" });
  });

  it("rejects a last workspace that is not a path", () => {
    expect(parsePrefs({ lastWorkspace: "https://example.com" }).lastWorkspace).toBeNull();
    expect(parsePrefs({ lastWorkspace: "/observe" }).lastWorkspace).toBe("/observe");
  });
});

describe("storage", () => {
  it("survives storage that throws", () => {
    const broken: PrefsStorage = { getItem: () => { throw new Error("blocked"); }, setItem: () => { throw new Error("blocked"); } };
    expect(loadPrefs(broken)).toEqual(DEFAULT_PREFS);
    const store = createPrefsStore(broken, document);
    expect(() => store.getState().enterNight()).not.toThrow();
    expect(store.getState().theme).toBe("night");
  });
});

describe("clampNightLevel", () => {
  it("rounds to 5% steps within 5-100%", () => {
    expect(clampNightLevel(0.01)).toBe(0.05);
    expect(clampNightLevel(0.42)).toBe(0.4);
    expect(clampNightLevel(1.3)).toBe(1);
    expect(clampNightLevel(Number.NaN)).toBe(0.4);
  });
});

describe("resolveTheme", () => {
  it("never resolves system to Night", () => {
    expect(resolveTheme("system", true)).toBe("daylight");
    expect(resolveTheme("system", false)).toBe("graphite");
    expect(resolveTheme("night", true)).toBe("night");
  });
});

describe("applyPrefs", () => {
  it("writes what the bootstrap writes", () => {
    applyPrefs({ ...DEFAULT_PREFS, theme: "night", nightLevel: 0.3, density: "compact" }, document);
    const root = document.documentElement;
    expect(root.dataset.theme).toBe("night");
    expect(root.dataset.density).toBe("compact");
    expect(root.style.getPropertyValue("--night-level")).toBe("0.3");
    expect(document.querySelector('meta[name="theme-color"]')?.getAttribute("content")).toBe("#000000");
  });
});

describe("the store", () => {
  it("enters Night remembering the day theme, and leaves to it", () => {
    const storage = memoryStorage();
    const store = createPrefsStore(storage, document);
    store.getState().setTheme("daylight");
    store.getState().enterNight();
    expect(store.getState()).toMatchObject({ theme: "night", dayTheme: "daylight" });
    expect(document.documentElement.dataset.theme).toBe("night");
    store.getState().leaveNight();
    expect(store.getState().theme).toBe("daylight");
    expect(JSON.parse(storage.data[PREFS_KEY]).theme).toBe("daylight");
  });

  it("resets the dimmer to 40%", () => {
    const store = createPrefsStore(memoryStorage(), document);
    store.getState().setNightLevel(0.1);
    expect(store.getState().nightLevel).toBe(0.1);
    store.getState().resetDimmer();
    expect(store.getState().nightLevel).toBe(0.4);
  });

  it("persists only preference fields", () => {
    const storage = memoryStorage();
    createPrefsStore(storage, document).getState().set({ characterShortcuts: false });
    expect(Object.keys(JSON.parse(storage.data[PREFS_KEY])).sort()).toEqual(Object.keys(DEFAULT_PREFS).sort());
  });
});
