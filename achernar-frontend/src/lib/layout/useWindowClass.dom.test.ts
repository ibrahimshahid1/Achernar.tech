// @vitest-environment jsdom
import { act, renderHook } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { useWindowClass } from "./useWindowClass";

/**
 * A resizable fake of window.matchMedia (jsdom has none). Each list keeps its
 * own listeners and fires "change" only when its match flips, as browsers do.
 */
function installViewport(width: number, height: number) {
  const size = { width, height };
  const lists: Array<{ query: string; matches: boolean; listeners: Set<() => void> }> = [];
  const evaluate = (query: string) => {
    const m = /^\((width|height) (>=|<) (\d+)px\)$/.exec(query);
    if (!m) throw new Error(`unexpected query ${query}`);
    const value = m[1] === "width" ? size.width : size.height;
    return m[2] === ">=" ? value >= Number(m[3]) : value < Number(m[3]);
  };
  const original = window.matchMedia;
  window.matchMedia = (query: string) => {
    const entry = { query, matches: evaluate(query), listeners: new Set<() => void>() };
    lists.push(entry);
    return {
      media: query,
      get matches() {
        return entry.matches;
      },
      addEventListener: (_type: string, listener: () => void) => entry.listeners.add(listener),
      removeEventListener: (_type: string, listener: () => void) => entry.listeners.delete(listener),
    } as unknown as MediaQueryList;
  };
  return {
    resize(nextWidth: number, nextHeight: number) {
      size.width = nextWidth;
      size.height = nextHeight;
      for (const entry of lists) {
        const next = evaluate(entry.query);
        if (next === entry.matches) continue;
        entry.matches = next;
        for (const listener of entry.listeners) listener();
      }
    },
    listenerCount: () => lists.reduce((n, entry) => n + entry.listeners.size, 0),
    restore: () => {
      window.matchMedia = original;
    },
  };
}

let restore: (() => void) | undefined;
afterEach(() => restore?.());

describe("useWindowClass", () => {
  it("has the real class on the first render and follows the window", () => {
    const viewport = installViewport(1280, 800);
    restore = viewport.restore;
    const { result } = renderHook(() => useWindowClass());
    expect(result.current).toEqual({ width: "large", compactHeight: false });

    act(() => viewport.resize(1180, 760));
    expect(result.current).toEqual({ width: "expanded", compactHeight: false });

    act(() => viewport.resize(780, 360));
    expect(result.current).toEqual({ width: "medium", compactHeight: true });

    act(() => viewport.resize(360, 780));
    expect(result.current).toEqual({ width: "compact", compactHeight: false });
  });

  it("does not re-render for a resize inside the same class", () => {
    const viewport = installViewport(900, 800);
    restore = viewport.restore;
    let renders = 0;
    renderHook(() => {
      renders += 1;
      return useWindowClass();
    });
    const settled = renders;
    act(() => viewport.resize(1000, 700));
    act(() => viewport.resize(1199, 600));
    expect(renders).toBe(settled);
  });

  it("removes its listeners on unmount", () => {
    const viewport = installViewport(1440, 900);
    restore = viewport.restore;
    const { unmount } = renderHook(() => useWindowClass());
    expect(viewport.listenerCount()).toBeGreaterThan(0);
    unmount();
    expect(viewport.listenerCount()).toBe(0);
  });
});
