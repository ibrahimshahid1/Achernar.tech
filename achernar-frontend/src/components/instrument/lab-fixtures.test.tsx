// @vitest-environment jsdom
import { cleanup, render } from "@testing-library/react";
import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import type { LabFixture } from "./lab-fixtures";

/*
 * Smoke test for the /__lab fixtures: every non-chart fixture renders, ids are
 * unique, and no fixture uses title=. uPlot needs matchMedia at import time and
 * a real canvas to draw, so TimeSeries fixtures are only listed, not rendered
 * (their logic is covered in timeSeriesModel.test.ts).
 */

let fixtures: readonly LabFixture[] = [];
let consoleError: ReturnType<typeof vi.spyOn>;

beforeAll(async () => {
  vi.stubGlobal("matchMedia", (query: string) => ({
    matches: false,
    media: query,
    addEventListener: () => {},
    removeEventListener: () => {},
    addListener: () => {},
    removeListener: () => {},
    onchange: null,
    dispatchEvent: () => false,
  }));
  fixtures = (await import("./lab-fixtures")).labFixtures;
});

afterAll(() => vi.unstubAllGlobals());

afterEach(() => {
  cleanup();
  consoleError?.mockRestore();
});

describe("lab fixtures", () => {
  it("have unique ids", () => {
    const ids = fixtures.map((f) => f.id);
    expect(new Set(ids).size).toBe(ids.length);
  });

  it("cover every M2 component", () => {
    const components = new Set(fixtures.map((f) => f.component));
    for (const name of [
      "StatusGlyph",
      "StatusChip",
      "Readout",
      "KeyValueList",
      "Pane",
      "Toolbar",
      "NumberField",
      "PlannedNotice",
      "TimeSeries",
      "PaneBoundary",
      "WorkspaceBoundary",
    ]) {
      expect(components.has(name)).toBe(true);
    }
  });

  it("cover every Readout state from plan 4.8", () => {
    const states = new Set(fixtures.filter((f) => f.component === "Readout").map((f) => f.state.split(" ")[0].replace(",", "")));
    for (const s of ["live", "stale", "unknown", "unavailable", "unsupported", "estimate"]) expect(states.has(s)).toBe(true);
  });

  it("render without throwing and without title attributes", () => {
    consoleError = vi.spyOn(console, "error").mockImplementation(() => {}); // the boundary fixtures throw on purpose
    for (const fixture of fixtures.filter((f) => f.component !== "TimeSeries")) {
      const { container, unmount } = render(<>{fixture.render()}</>);
      expect(container.innerHTML.length).toBeGreaterThan(0);
      expect(container.querySelector("[title]")).toBeNull();
      unmount();
    }
  });
});
