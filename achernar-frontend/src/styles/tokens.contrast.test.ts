import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";

// Token contrast test (redesign plan 3.3 and 9.4). It parses tokens.css and
// holds every theme to the section 3.3 minima, so a token edit cannot quietly
// break a contrast requirement. Ratios are WCAG 2.x relative-luminance ratios.

type Theme = "graphite" | "night" | "daylight";
type Tokens = Record<string, string>;

const css = readFileSync(new URL("./tokens.css", import.meta.url), "utf8");

const SELECTORS: Record<Theme, RegExp> = {
    graphite: /:root,\s*\[data-theme="graphite"\]\s*\{([^}]*)\}/,
    night: /\[data-theme="night"\]\s*\{([^}]*)\}/,
    daylight: /\[data-theme="daylight"\]\s*\{([^}]*)\}/,
};

function parseTheme(theme: Theme): Tokens {
    const block = SELECTORS[theme].exec(css);
    if (!block) throw new Error(`tokens.css has no ${theme} block`);
    const tokens: Tokens = {};
    for (const [, name, hex] of block[1].matchAll(/--ac-([\w-]+):\s*(#[0-9A-Fa-f]{6})\s*;/g)) {
        tokens[name] = hex;
    }
    return tokens;
}

const THEMES: Record<Theme, Tokens> = {
    graphite: parseTheme("graphite"),
    night: parseTheme("night"),
    daylight: parseTheme("daylight"),
};

function channel(value: number): number {
    const c = value / 255;
    return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
}

function rgb(hex: string): [number, number, number] {
    return [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16)) as [number, number, number];
}

function luminance(hex: string): number {
    const [r, g, b] = rgb(hex);
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b);
}

function contrast(a: string, b: string): number {
    const [hi, lo] = [luminance(a), luminance(b)].sort((x, y) => y - x);
    return (hi + 0.05) / (lo + 0.05);
}

function token(theme: Theme, name: string): string {
    const value = THEMES[theme][name];
    if (!value) throw new Error(`--ac-${name} is missing from the ${theme} block`);
    return value;
}

function minContrast(theme: Theme, fgs: string[], bgs: string[]): number {
    return Math.min(...fgs.flatMap((fg) => bgs.map((bg) => contrast(token(theme, fg), token(theme, bg)))));
}

const TEXT_SURFACES = ["bg", "surface-1", "surface-2", "surface-3", "selection"];
const CONTROL_SURFACES = ["bg", "surface-1", "surface-2", "surface-3"];
const STATUS = ["off", "standby", "normal", "active", "caution", "serious", "critical"];
const TINTS = STATUS.map((level) => `tint-${level}`);
const WELLS = ["viewport", "plot"];
const SERIES = [1, 2, 3, 4, 5, 6, 7, 8].map((i) => `viz-${i}`);

// The HUD plate (--ac-well-plate) composited over the brightest pixel a well can
// show: white, or in Night a white pixel after the luma-to-red filter.
function plateOverBrightest(theme: Theme): string {
    const alpha = theme === "night" ? 0.85 : 0.78;
    const base = theme === "night" ? [255, 0, 0] : [255, 255, 255];
    return `#${base.map((c) => Math.round(c * (1 - alpha)).toString(16).padStart(2, "0")).join("")}`;
}

interface Requirement {
    name: string;
    target: number;
    /** The section 3.3 table value per theme: Graphite, Night, Daylight. */
    table: [number, number, number];
    measure: (theme: Theme) => number;
}

const REQUIREMENTS: Requirement[] = [
    { name: "fg on bg, surface-1/2/3, selection", target: 4.5, table: [9.77, 4.82, 13.47], measure: (t) => minContrast(t, ["fg"], TEXT_SURFACES) },
    { name: "fg-secondary on the same surfaces", target: 4.5, table: [6.54, 4.65, 6.85], measure: (t) => minContrast(t, ["fg-secondary"], TEXT_SURFACES) },
    { name: "fg-tertiary on the same surfaces", target: 4.5, table: [4.92, 4.54, 4.63], measure: (t) => minContrast(t, ["fg-tertiary"], TEXT_SURFACES) },
    { name: "link on the same surfaces", target: 4.5, table: [4.61, 4.82, 4.65], measure: (t) => minContrast(t, ["link"], TEXT_SURFACES) },
    { name: "accent-fg on accent", target: 4.5, table: [4.63, 5.25, 4.64], measure: (t) => minContrast(t, ["accent-fg"], ["accent"]) },
    { name: "border-strong on bg, surface-1/2/3", target: 3, table: [3.1, 3.17, 3.12], measure: (t) => minContrast(t, ["border-strong"], CONTROL_SURFACES) },
    {
        name: "ring on every surface a focused control can sit on",
        target: 3,
        table: [9.94, 4.82, 3.12],
        measure: (t) => minContrast(t, ["ring"], [...CONTROL_SURFACES, "popover", "selection", ...TINTS, ...WELLS]),
    },
    { name: "status glyphs on the text surfaces", target: 3, table: [4.6, 3.07, 4.61], measure: (t) => minContrast(t, STATUS.map((s) => `status-${s}`), TEXT_SURFACES) },
    {
        name: "status glyph on its own tint",
        target: 3,
        table: [5.24, 3.15, 5.18],
        measure: (t) => Math.min(...STATUS.map((s) => contrast(token(t, `status-${s}`), token(t, `tint-${s}`)))),
    },
    { name: "fg label on any status tint", target: 4.5, table: [9.98, 4.83, 15.14], measure: (t) => minContrast(t, ["fg"], TINTS) },
    { name: "well-fg on viewport/plot", target: 4.5, table: [16.12, 5.25, 16.12], measure: (t) => minContrast(t, ["well-fg"], WELLS) },
    { name: "well-fg-muted on viewport/plot", target: 4.5, table: [8.52, 4.95, 8.52], measure: (t) => minContrast(t, ["well-fg-muted"], WELLS) },
    { name: "viz-axis on viewport/plot", target: 3, table: [3.13, 3.35, 3.13], measure: (t) => minContrast(t, ["viz-axis"], WELLS) },
    { name: "viz-1..8 on viewport/plot", target: 3, table: [4.01, 3.19, 4.01], measure: (t) => minContrast(t, SERIES, WELLS) },
    {
        name: "well-fg-muted on the HUD plate over the brightest pixel",
        target: 4.5,
        table: [5.11, 4.58, 5.11],
        // Daylight wells carry data-theme="graphite", so they resolve to the Graphite set.
        measure: (t) => contrast(token(t === "daylight" ? "graphite" : t, "well-fg-muted"), plateOverBrightest(t)),
    },
];

const ORDER: Theme[] = ["graphite", "night", "daylight"];

describe("design token contrast (plan 3.3)", () => {
    it("parses all 47 colour tokens in every theme", () => {
        for (const theme of ORDER) expect(Object.keys(THEMES[theme])).toHaveLength(47);
    });

    it("keeps Night red-only: every token has G = B = 0", () => {
        for (const [name, hex] of Object.entries(THEMES.night)) {
            const [, g, b] = rgb(hex);
            expect({ name, g, b }).toEqual({ name, g: 0, b: 0 });
        }
    });

    for (const requirement of REQUIREMENTS) {
        for (const [i, theme] of ORDER.entries()) {
            it(`${requirement.name} (${theme}) meets ${requirement.target}:1`, () => {
                const measured = requirement.measure(theme);
                expect(measured).toBeGreaterThanOrEqual(requirement.target);
                // Also match the published table, so the table and the tokens move together.
                expect(Math.abs(measured - requirement.table[i])).toBeLessThan(0.006);
            });
        }
    }

    // These fail by design and are handled by rules, not tokens (plan 3.3). They
    // are pinned, so a token edit that moves them gets reviewed against the rule.
    describe("pinned by-design failures", () => {
        it("border-strong on selection: selectable rows contain no form controls", () => {
            expect(ORDER.map((t) => contrast(token(t, "border-strong"), token(t, "selection")).toFixed(2))).toEqual(["2.59", "3.07", "2.80"]);
        });

        it("link vs fg: inline links are always underlined", () => {
            expect(ORDER.map((t) => contrast(token(t, "link"), token(t, "fg")).toFixed(2))).toEqual(["2.12", "1.00", "2.90"]);
        });

        it("Daylight fg and status inside a well: wells re-scope to Graphite", () => {
            // The plan's reference row reads 1.11 / 3.2; recomputed over viewport and plot it is 1.08 / 3.12.
            expect(minContrast("daylight", ["fg"], WELLS).toFixed(2)).toBe("1.08");
            expect(minContrast("daylight", STATUS.map((s) => `status-${s}`), WELLS).toFixed(2)).toBe("3.12");
        });
    });
});
