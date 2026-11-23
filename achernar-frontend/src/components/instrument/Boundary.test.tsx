// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { lazy, useState, type ReactElement } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { PaneBoundary, WorkspaceBoundary } from "./Boundary";
import { describeError } from "./describeError";

let consoleError: ReturnType<typeof vi.spyOn>;
beforeEach(() => {
  // React logs caught render errors; keep the test output readable.
  consoleError = vi.spyOn(console, "error").mockImplementation(() => {});
});
afterEach(() => {
  cleanup();
  consoleError.mockRestore();
});

function Bomb({ armed }: { armed: { current: boolean } }) {
  if (armed.current) throw new Error("viewer exploded");
  return <p>Viewer content</p>;
}

describe("PaneBoundary and WorkspaceBoundary (plan D22)", () => {
  it("shows a static fallback with the error and Reload pane when a child throws", () => {
    const onError = vi.fn();
    render(
      <div>
        <p>Header with Stop</p>
        <PaneBoundary name="Viewer" onError={onError}>
          <Bomb armed={{ current: true }} />
        </PaneBoundary>
      </div>,
    );
    expect(screen.getByText("Header with Stop")).toBeTruthy();
    expect(screen.getByText("Viewer failed to render")).toBeTruthy();
    expect(screen.getByText("Error: viewer exploded")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Reload pane" })).toBeTruthy();
    expect(screen.queryByRole("alert")).toBeNull();
    expect(onError).toHaveBeenCalledTimes(1);
    expect((onError.mock.calls[0][0] as Error).message).toBe("viewer exploded");
  });

  it("Reload pane remounts the children", () => {
    const armed = { current: true };
    render(
      <PaneBoundary name="Viewer">
        <Bomb armed={armed} />
      </PaneBoundary>,
    );
    expect(screen.getByText("Viewer failed to render")).toBeTruthy();
    armed.current = false;
    fireEvent.click(screen.getByRole("button", { name: "Reload pane" }));
    expect(screen.getByText("Viewer content")).toBeTruthy();
    expect(screen.queryByText("Viewer failed to render")).toBeNull();
  });

  it("keeps sibling panes rendering when one fails", () => {
    render(
      <>
        <PaneBoundary name="Viewer">
          <Bomb armed={{ current: true }} />
        </PaneBoundary>
        <PaneBoundary name="Inspector">
          <p>Inspector content</p>
        </PaneBoundary>
      </>,
    );
    expect(screen.getByText("Viewer failed to render")).toBeTruthy();
    expect(screen.getByText("Inspector content")).toBeTruthy();
  });

  it("WorkspaceBoundary offers Reload workspace", () => {
    render(
      <WorkspaceBoundary name="Observe">
        <Bomb armed={{ current: true }} />
      </WorkspaceBoundary>,
    );
    expect(screen.getByText("Observe failed to render")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Reload workspace" })).toBeTruthy();
  });

  it("shows static loading text while a child suspends, then the content", async () => {
    let resolve: (m: { default: () => ReactElement }) => void = () => {};
    const Lazy = lazy(() => new Promise<{ default: () => ReactElement }>((r) => (resolve = r)));
    function Host() {
      const [show] = useState(true);
      return show ? <Lazy /> : null;
    }
    render(
      <PaneBoundary name="Trends">
        <Host />
      </PaneBoundary>,
    );
    const loading = screen.getByText("Loading Trends…");
    expect(loading.className).not.toMatch(/animate-/);
    await act(async () => {
      resolve({ default: () => <p>Trends chart</p> });
    });
    expect(await screen.findByText("Trends chart")).toBeTruthy();
  });

  it("describes thrown non-errors", () => {
    expect(describeError("boom")).toBe("boom");
    expect(describeError({ code: 7 })).toBe('{"code":7}');
    expect(describeError(new TypeError("x"))).toBe("TypeError: x");
  });
});
