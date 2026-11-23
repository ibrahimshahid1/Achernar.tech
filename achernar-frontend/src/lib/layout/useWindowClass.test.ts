import { createElement } from "react";
import { renderToString } from "react-dom/server";
import { describe, expect, it } from "vitest";
import {
  FALLBACK_WINDOW_CLASS,
  readWindowClass,
  useWindowClass,
  WINDOW_CLASS_QUERIES,
  type MatchMediaLike,
} from "./useWindowClass";

/** Evaluates the hook's own query strings against a fixed viewport. */
function viewport(width: number, height: number): MatchMediaLike {
  return (query) => {
    const m = /^\((width|height) (>=|<) (\d+)px\)$/.exec(query);
    if (!m) throw new Error(`unexpected query ${query}`);
    const value = m[1] === "width" ? width : height;
    const limit = Number(m[3]);
    return { matches: m[2] === ">=" ? value >= limit : value < limit };
  };
}

describe("readWindowClass", () => {
  it.each([
    [320, "compact"],
    [599, "compact"],
    [600, "medium"],
    [839, "medium"],
    [840, "expanded"],
    [1180, "expanded"],
    [1199, "expanded"],
    [1200, "large"],
    [1600, "large"],
    [2560, "large"],
  ] as const)("classifies %i px wide as %s", (width, expected) => {
    expect(readWindowClass(viewport(width, 900))).toEqual({ width: expected, compactHeight: false });
  });

  it("marks compact height under 480 px tall, at any width", () => {
    expect(readWindowClass(viewport(780, 360))).toEqual({ width: "medium", compactHeight: true });
    expect(readWindowClass(viewport(1920, 479))).toEqual({ width: "large", compactHeight: true });
    expect(readWindowClass(viewport(1920, 480))).toEqual({ width: "large", compactHeight: false });
    expect(readWindowClass(viewport(360, 780))).toEqual({ width: "compact", compactHeight: false });
  });

  it("returns one shared object per class", () => {
    expect(readWindowClass(viewport(900, 700))).toBe(readWindowClass(viewport(1100, 650)));
    expect(Object.isFrozen(readWindowClass(viewport(900, 700)))).toBe(true);
  });

  it("falls back to the Large class without matchMedia", () => {
    expect(readWindowClass(undefined)).toBe(FALLBACK_WINDOW_CLASS);
    expect(FALLBACK_WINDOW_CLASS).toEqual({ width: "large", compactHeight: false });
  });

  it("uses the breakpoints theme.css gives sm, md and lg", () => {
    expect(WINDOW_CLASS_QUERIES).toEqual({
      medium: "(width >= 600px)",
      expanded: "(width >= 840px)",
      large: "(width >= 1200px)",
      compactHeight: "(height < 480px)",
    });
  });
});

describe("useWindowClass without a window", () => {
  it("server-renders the fallback and never touches window", () => {
    expect(typeof window).toBe("undefined");
    expect(readWindowClass()).toBe(FALLBACK_WINDOW_CLASS);
    function Probe() {
      const { width, compactHeight } = useWindowClass();
      return createElement("span", null, `${width}:${compactHeight}`);
    }
    expect(renderToString(createElement(Probe))).toBe("<span>large:false</span>");
  });
});
