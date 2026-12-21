// @vitest-environment jsdom
import { cleanup, render, screen } from "@testing-library/react";
import { isValidElement } from "react";
import { MemoryRouter, Navigate, Outlet, useLocation, useRoutes, type RouteObject } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";

// uPlot (through the instrument kit) reads matchMedia at import; jsdom has none.
vi.hoisted(() => {
  if (typeof window.matchMedia !== "function") {
    window.matchMedia = ((media: string) => ({
      matches: false,
      media,
      onchange: null,
      addEventListener() {},
      removeEventListener() {},
      addListener() {},
      removeListener() {},
      dispatchEvent: () => false,
    })) as unknown as typeof window.matchMedia;
  }
});
// The table is under test, not the shell around it.
vi.mock("./AppShell", () => ({ default: () => null }));

const { usePrefs } = await import("@/lib/theme/prefs");
const { DASHBOARD_REDIRECT_TARGET, DEFAULT_WORKSPACE, RUN_REDIRECT_TARGET, SHELL_ROUTES } = await import("./routes");
const { resolveHome } = await import("@/shell/workspaces");

afterEach(() => {
  cleanup();
  usePrefs.setState({ lastWorkspace: null });
});

function Where() {
  const location = useLocation();
  return <p data-testid="where">{`${location.pathname}${location.search}`}</p>;
}

/** The shell's route table with a bare layout and each page replaced by its path; redirects stay real. */
function stubbed(): RouteObject[] {
  const root = SHELL_ROUTES[0];
  const children = (root.children ?? []).map((child): RouteObject => {
    if (child.index) return child;
    const redirect = isValidElement(child.element) && child.element.type === Navigate;
    return redirect ? child : { path: child.path, element: <span>{`page:${child.path}`}</span> };
  });
  return [{ path: root.path, element: <><Outlet /><Where /></>, children }];
}

function Table() {
  return useRoutes(stubbed());
}

function at(path: string) {
  render(<MemoryRouter initialEntries={[path]}><Table /></MemoryRouter>);
  return screen.getByTestId("where").textContent;
}

describe("routes (plan 5.2)", () => {
  it("/ defaults to /overview", () => {
    expect(DEFAULT_WORKSPACE).toBe("/overview");
    expect(at("/")).toBe("/overview");
  });

  it("/ returns to the last workspace stored on this device", () => {
    usePrefs.setState({ lastWorkspace: "/equipment" });
    expect(at("/")).toBe("/equipment");
  });

  it("resolveHome accepts workspace routes only", () => {
    expect(resolveHome(null)).toBe("/overview");
    expect(resolveHome("/observe/focus")).toBe("/observe/focus");
    expect(resolveHome("/equipment/mount")).toBe("/equipment/mount");
    expect(resolveHome("/plan")).toBe("/plan");
    for (const notAWorkspace of ["/legacy", "/settings", "/dashboard", "/nope", "/observe/other", "observe"]) {
      expect(resolveHome(notAWorkspace), notAWorkspace).toBe("/overview");
    }
  });

  it("/dashboard goes to /overview and /run to /observe", () => {
    expect(DASHBOARD_REDIRECT_TARGET).toBe("/overview");
    expect(RUN_REDIRECT_TARGET).toBe("/observe");
    expect(at("/dashboard")).toBe("/overview");
    expect(screen.getByText("page:overview")).toBeTruthy();
    cleanup();
    expect(at("/run")).toBe("/observe");
    expect(screen.getByText(/^page:observe/)).toBeTruthy();
  });

  it("every workspace route resolves, and unknown paths reach Not found instead of a redirect", () => {
    const cases: Array<[string, string]> = [
      ["/observe", "page:observe"],
      ["/observe/focus", "page:observe/focus"],
      ["/overview", "page:overview"],
      ["/equipment", "page:equipment"],
      ["/equipment/focuser", "page:equipment/:kind"],
      ["/intelligence", "page:intelligence"],
      ["/intelligence/cloud", "page:intelligence/cloud"],
      ["/diagnostics", "page:diagnostics"],
      ["/diagnostics/activity", "page:diagnostics/activity"],
      ["/plan", "page:plan"],
      ["/library", "page:library"],
      ["/settings", "page:settings"],
      ["/legacy", "page:*"],
      ["/somewhere/else", "page:*"],
    ];
    for (const [path, page] of cases) {
      expect(at(path), path).toBe(path);
      expect(screen.getByText(page)).toBeTruthy();
      cleanup();
    }
  });
});
