// @vitest-environment jsdom
import { act, cleanup, render } from "@testing-library/react";
import { useRef } from "react";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import {
  readThemeTokens,
  resolveAmbientTheme,
  resolveTheme,
  useAmbientTheme,
  useThemeTokens,
  wellThemeFor,
  type ThemeTokenState,
} from "./useThemeTokens";

/*
 * jsdom matches stylesheet rules in getComputedStyle but does not inherit
 * custom properties, so these rules target [data-theme] elements directly,
 * which is exactly how a well is read: from its own data-theme.
 */
const CSS = `
  [data-theme="graphite"] { --ac-viz-1: #4084E7; --ac-well-fg-muted: #ABABAB; --ac-plot: #070C16; --text-xs: 11px; }
  [data-theme="night"] { --ac-viz-1: #FF0000; --ac-well-fg-muted: #F70000; --ac-plot: #000000; --text-xs: 12px; }
  [data-theme="daylight"] { --ac-viz-1: #4084E7; --ac-well-fg-muted: #5D6167; --ac-plot: #070C16; --text-xs: 11px; }
`;

let style: HTMLStyleElement;
beforeEach(() => {
  style = document.createElement("style");
  style.textContent = CSS;
  document.head.appendChild(style);
  document.documentElement.setAttribute("data-theme", "graphite");
});
afterEach(() => {
  cleanup();
  style.remove();
  document.documentElement.removeAttribute("data-theme");
});

describe("theme resolution", () => {
  it("wells keep a dark theme: Daylight resolves to Graphite", () => {
    expect(wellThemeFor("daylight")).toBe("graphite");
    expect(wellThemeFor("night")).toBe("night");
    expect(wellThemeFor("graphite")).toBe("graphite");
  });

  it("resolves an element's own or nearest data-theme, and the ambient one from its parent", () => {
    const outer = document.createElement("div");
    outer.setAttribute("data-theme", "daylight");
    const well = document.createElement("div");
    well.setAttribute("data-theme", "graphite");
    outer.appendChild(well);
    document.body.appendChild(outer);
    expect(resolveTheme(well)).toBe("graphite");
    expect(resolveAmbientTheme(well)).toBe("daylight");
    outer.remove();
  });

  it("reads hex tokens from the element it is given", () => {
    const el = document.createElement("div");
    el.setAttribute("data-theme", "night");
    document.body.appendChild(el);
    const tokens = readThemeTokens(el);
    expect(tokens.viz[0]).toBe("#FF0000");
    expect(tokens.wellFgMuted).toBe("#F70000");
    expect(tokens.textXsPx).toBe(12);
    el.remove();
  });
});

describe("useThemeTokens", () => {
  function Probe({ theme, onState }: { theme: string; onState: (s: ThemeTokenState) => void }) {
    const ref = useRef<HTMLDivElement>(null);
    const state = useThemeTokens(ref);
    onState(state);
    return <div ref={ref} data-theme={theme} />;
  }

  it("reads tokens on mount", () => {
    let last: ThemeTokenState | null = null;
    render(<Probe theme="graphite" onState={(s) => (last = s)} />);
    expect(last!.theme).toBe("graphite");
    expect(last!.tokens!.viz[0]).toBe("#4084E7");
    expect(last!.version).toBe(1);
  });

  it("bumps the version when the element's data-theme changes", () => {
    let last: ThemeTokenState | null = null;
    const { rerender } = render(<Probe theme="graphite" onState={(s) => (last = s)} />);
    const before = last!.version;
    rerender(<Probe theme="night" onState={(s) => (last = s)} />);
    expect(last!.theme).toBe("night");
    expect(last!.tokens!.viz[0]).toBe("#FF0000");
    expect(last!.version).toBeGreaterThan(before);
  });

  it("re-reads after a data-theme mutation outside React", async () => {
    let last: ThemeTokenState | null = null;
    const { container } = render(<Probe theme="graphite" onState={(s) => (last = s)} />);
    const el = container.querySelector("div")!;
    const before = last!.version;
    await act(async () => {
      el.setAttribute("data-theme", "night");
      await Promise.resolve(); // MutationObserver callbacks run as microtasks
    });
    expect(last!.theme).toBe("night");
    expect(last!.tokens!.wellFgMuted).toBe("#F70000");
    expect(last!.version).toBeGreaterThan(before);
  });

  it("does not bump when an unrelated data-theme changes", async () => {
    let last: ThemeTokenState | null = null;
    render(<Probe theme="graphite" onState={(s) => (last = s)} />);
    const before = last!.version;
    const other = document.createElement("div");
    document.body.appendChild(other);
    await act(async () => {
      other.setAttribute("data-theme", "daylight");
      await Promise.resolve();
    });
    expect(last!.version).toBe(before);
    other.remove();
  });
});

describe("useAmbientTheme", () => {
  function Well({ onTheme }: { onTheme: (t: string | null) => void }) {
    const ref = useRef<HTMLDivElement>(null);
    const ambient = useAmbientTheme(ref);
    onTheme(ambient);
    return <div ref={ref} data-slot="well" data-theme={ambient ? wellThemeFor(ambient) : undefined} />;
  }

  it("follows the surrounding scope, and the well re-scopes Daylight to Graphite", async () => {
    let ambient: string | null = null;
    const { container } = render(
      <div data-theme="daylight">
        <Well onTheme={(t) => (ambient = t)} />
      </div>,
    );
    expect(ambient).toBe("daylight");
    const well = container.querySelector<HTMLElement>("[data-slot=well]")!;
    expect(well.dataset.theme).toBe("graphite");
    await act(async () => {
      container.querySelector<HTMLElement>("div")!.setAttribute("data-theme", "night");
      await Promise.resolve();
    });
    expect(ambient).toBe("night");
    expect(well.dataset.theme).toBe("night");
  });
});
