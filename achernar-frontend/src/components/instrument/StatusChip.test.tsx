// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { QUALIFIERS, SEVERITIES } from "@/lib/status/vocabulary";
import { PlannedNotice } from "./PlannedNotice";
import { StatusChip } from "./StatusChip";
import { StatusGlyph } from "./StatusGlyph";

afterEach(cleanup);

const NNBSP = "\u202F";
const LEVELS = [...SEVERITIES, ...QUALIFIERS];

describe("StatusGlyph (plan 4.2)", () => {
  it("is decorative: aria-hidden, not focusable, drawn in currentColor", () => {
    const { container } = render(
      <>
        {LEVELS.map((level) => (
          <StatusGlyph key={level} level={level} />
        ))}
      </>,
    );
    const glyphs = container.querySelectorAll("svg[data-slot=status-glyph]");
    expect(glyphs).toHaveLength(LEVELS.length);
    for (const glyph of glyphs) {
      expect(glyph.getAttribute("aria-hidden")).toBe("true");
      expect(glyph.getAttribute("focusable")).toBe("false");
      const painted = [...glyph.querySelectorAll("*")].flatMap((n) => [n.getAttribute("fill"), n.getAttribute("stroke")]);
      const colours = painted.filter((c) => c && c !== "none");
      // Severity shapes paint with currentColor; Lucide icons stroke currentColor on the svg.
      for (const c of colours) expect(c).toBe("currentColor");
    }
    expect(screen.queryAllByRole("img")).toHaveLength(0);
  });

  it("draws a distinct shape per severity", () => {
    const { container } = render(
      <>
        {SEVERITIES.map((level) => (
          <StatusGlyph key={level} level={level} />
        ))}
      </>,
    );
    const shapes = [...container.querySelectorAll("svg")].map((svg) => svg.innerHTML);
    expect(new Set(shapes).size).toBe(SEVERITIES.length);
  });

  it("takes the level's colour token unless told to inherit", () => {
    const { container, rerender } = render(<StatusGlyph level="caution" />);
    expect(container.querySelector("svg")!.getAttribute("class")).toContain("text-status-caution");
    rerender(<StatusGlyph level="caution" inheritColor />);
    expect(container.querySelector("svg")!.getAttribute("class")).not.toContain("text-status-caution");
  });
});

describe("StatusChip (plan 4.2, 4.8)", () => {
  it("carries its meaning in text, with the glyph hidden", () => {
    const { container } = render(<StatusChip level="serious" label="Rejected: camera_busy" />);
    const chip = container.querySelector<HTMLElement>("[data-slot=status-chip]")!;
    expect(chip.textContent).toBe("Rejected: camera_busy");
    expect(chip.querySelector("svg")!.getAttribute("aria-hidden")).toBe("true");
    expect(screen.getByText("Rejected: camera_busy")).toBeTruthy();
  });

  it("renders detail and age as '· detail · 6 s'", () => {
    const { container } = render(<StatusChip level="active" label="Exposing" detail="est. 42 of 120 s" age={6_000} />);
    expect(container.textContent).toBe(`Exposing · est. 42 of 120 s · 6${NNBSP}s`);
  });

  it("computes the age from since and now", () => {
    const { container } = render(<StatusChip level="stale" label="Stale" since={10_000} now={16_500} />);
    expect(container.textContent).toBe(`Stale · 6${NNBSP}s`);
  });

  it("gives Caution and above, and Stale, a 600 label in Night only", () => {
    for (const level of LEVELS) {
      const { container, unmount } = render(<StatusChip level={level} label="L" />);
      const label = container.querySelector("[data-slot=status-chip] span span")!;
      const elevated = ["caution", "serious", "critical", "stale"].includes(level);
      expect(label.className.includes("night:font-semibold")).toBe(elevated);
      expect(label.className).not.toMatch(/(^| )font-semibold/);
      unmount();
    }
  });

  it("keeps the label in fg: colour is never the only channel", () => {
    const { container } = render(<StatusChip level="critical" label="Link lost" />);
    const chip = container.querySelector<HTMLElement>("[data-slot=status-chip]")!;
    expect(chip.className).toContain("text-fg");
    expect(chip.className).not.toContain("text-status-critical");
    expect(chip.querySelector("svg")!.getAttribute("class")).toContain("text-status-critical");
  });

  it("tints only the banner variant", () => {
    const { container, rerender } = render(<StatusChip level="caution" label="Stale" />);
    expect(container.firstElementChild!.className).not.toContain("bg-tint-caution");
    rerender(<StatusChip level="caution" label="Stale" variant="banner" />);
    const banner = container.firstElementChild!;
    expect(banner.className).toContain("bg-tint-caution");
    expect(banner.className).toContain("border-l-status-caution");
  });

  it("is a button with a visible focus outline when clickable", () => {
    const onClick = vi.fn();
    render(<StatusChip level="caution" label="Stale" age={6_000} onClick={onClick} />);
    const button = screen.getByRole("button", { name: `Stale · 6${NNBSP}s` });
    expect(button.className).toContain("focus-visible:outline-solid");
    fireEvent.click(button);
    expect(onClick).toHaveBeenCalledTimes(1);
  });

  it("uses no title attribute anywhere", () => {
    const { container } = render(<StatusChip level="unknown" label="Unknown" detail="d" age={1} />);
    expect(container.querySelector("[title]")).toBeNull();
  });
});

describe("PlannedNotice (plan 4.8)", () => {
  it("names the feature and the dependency, with nothing to click", () => {
    const { container } = render(<PlannedNotice feature="Plan Tonight" requires="the offline ephemeris (M10)." />);
    expect(container.textContent).toBe("Planned — Plan Tonight. Requires the offline ephemeris (M10).");
    expect(container.querySelector("svg")!.getAttribute("aria-hidden")).toBe("true");
    expect(container.querySelector("button, a, input")).toBeNull();
  });
});
