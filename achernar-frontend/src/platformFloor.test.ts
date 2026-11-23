// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import html from "../index.html?raw";

// The two classic scripts in index.html run before any CSS or module loads:
// the engine-floor check (plan 8.7) and the no-flash theme bootstrap (plan 3.13).
// They are executed here as written in index.html.

function inlineScript(id: string): string {
    const match = new RegExp(`<script id="${id}">([\\s\\S]*?)</script>`).exec(html);
    if (!match) throw new Error(`index.html has no <script id="${id}">`);
    return match[1];
}

const run = (id: string) => new Function(inlineScript(id))();

// Node 25+ defines its own global localStorage (undefined without
// --localstorage-file), which shadows jsdom's. Use one in-memory Storage so the
// test behaves the same on CI's Node 20 and on newer local Node versions.
const entries = new Map<string, string>();
const memoryStorage: Storage = {
    getItem: (key) => entries.get(key) ?? null,
    setItem: (key, value) => void entries.set(key, String(value)),
    removeItem: (key) => void entries.delete(key),
    clear: () => entries.clear(),
    key: (index) => [...entries.keys()][index] ?? null,
    get length() {
        return entries.size;
    },
};
Object.defineProperty(globalThis, "localStorage", { value: memoryStorage, configurable: true, writable: true });

type Stubbed = Window & { CSSLayerBlockRule?: unknown; CSSPropertyRule?: unknown; CSS?: unknown };
const win = window as Stubbed;
const saved = { css: win.CSS, layer: win.CSSLayerBlockRule, property: win.CSSPropertyRule };

function modernEngine(overrides: Partial<{ colorMix: boolean; layer: boolean; property: boolean }> = {}) {
    const { colorMix = true, layer = true, property = true } = overrides;
    win.CSS = { supports: (_prop: string, value: string) => (value.startsWith("color-mix(") ? colorMix : true) };
    win.CSSLayerBlockRule = layer ? function CSSLayerBlockRule() {} : undefined;
    win.CSSPropertyRule = property ? function CSSPropertyRule() {} : undefined;
}

beforeEach(() => {
    document.documentElement.removeAttribute("data-engine");
    document.documentElement.removeAttribute("data-theme");
    document.documentElement.removeAttribute("data-density");
    document.documentElement.style.removeProperty("--night-level");
    document.head.innerHTML = '<meta name="theme-color" content="#0D0E11">';
    document.body.innerHTML = '<div id="root"></div>';
    localStorage.clear();
});

afterEach(() => {
    win.CSS = saved.css;
    win.CSSLayerBlockRule = saved.layer;
    win.CSSPropertyRule = saved.property;
});

describe("engine floor splash", () => {
    it("leaves the root empty on an engine at or above the floor", () => {
        modernEngine();
        run("engine-floor");
        expect(document.documentElement.dataset.engine).toBeUndefined();
        expect(document.getElementById("root")!.innerHTML).toBe("");
    });

    it.each([
        ["no color-mix() (Chrome < 111)", { colorMix: false }],
        ["no @layer (Safari < 15.4)", { layer: false }],
        ["no @property (Safari < 16.4, Firefox < 128)", { property: false }],
    ])("shows the splash when there is %s", (_label, gap) => {
        modernEngine(gap);
        run("engine-floor");
        expect(document.documentElement.dataset.engine).toBe("unsupported");
        expect(document.getElementById("root")!.textContent).toContain("Achernar needs a newer browser engine");
    });

    it("shows the splash when CSS.supports is missing entirely", () => {
        win.CSS = undefined;
        run("engine-floor");
        expect(document.documentElement.dataset.engine).toBe("unsupported");
    });
});

describe("no-flash theme bootstrap", () => {
    const meta = () => document.querySelector('meta[name="theme-color"]')!.getAttribute("content");

    it("defaults to Graphite, regular density and a 40% dimmer", () => {
        run("theme-bootstrap");
        expect(document.documentElement.dataset.theme).toBe("graphite");
        expect(document.documentElement.dataset.density).toBe("regular");
        expect(document.documentElement.style.getPropertyValue("--night-level")).toBe("0.4");
        expect(meta()).toBe("#0D0E11");
    });

    it("restores Night with its dimmer level and a black theme colour", () => {
        localStorage.setItem("achernar.prefs.v1", JSON.stringify({ theme: "night", nightLevel: 0.2, density: "compact" }));
        run("theme-bootstrap");
        expect(document.documentElement.dataset.theme).toBe("night");
        expect(document.documentElement.dataset.density).toBe("compact");
        expect(document.documentElement.style.getPropertyValue("--night-level")).toBe("0.2");
        expect(meta()).toBe("#000000");
    });

    it("ignores an out-of-range dimmer and unparseable preferences", () => {
        localStorage.setItem("achernar.prefs.v1", JSON.stringify({ theme: "night", nightLevel: 0 }));
        run("theme-bootstrap");
        expect(document.documentElement.style.getPropertyValue("--night-level")).toBe("0.4");

        localStorage.setItem("achernar.prefs.v1", "{not json");
        run("theme-bootstrap");
        expect(document.documentElement.dataset.theme).toBe("graphite");
    });

    it("follows the OS between Graphite and Daylight for System, never Night", () => {
        localStorage.setItem("achernar.prefs.v1", JSON.stringify({ theme: "system" }));
        const original = window.matchMedia;
        window.matchMedia = ((query: string) => ({ matches: query === "(prefers-color-scheme: light)" })) as typeof window.matchMedia;
        try {
            run("theme-bootstrap");
            expect(document.documentElement.dataset.theme).toBe("daylight");
            expect(meta()).toBe("#EEF0F3");
        } finally {
            window.matchMedia = original;
        }
    });
});
