// @vitest-environment jsdom
import { cleanup, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { fixed } from "@/lib/format";
import { Readout } from "./Readout";

afterEach(cleanup);

const NNBSP = "\u202F";
const NBSP = "\u00A0";
const DASH = "—";

const group = (name: string) => screen.getByRole("group", { name });
const valueSlot = (el: HTMLElement) => el.querySelector<HTMLElement>("[data-slot=readout-value]")!;
const meta = (el: HTMLElement) => el.querySelector<HTMLElement>("[data-slot=readout-meta]")?.textContent ?? null;

describe("Readout states (plan 4.8)", () => {
  it("live: mono value, unit, and method · n · age in meta", () => {
    render(<Readout label="HFR" value={2.84} unit="px" format={fixed(2)} state="live" method="classical" n="38 stars" age={600} />);
    const readout = group("HFR");
    expect(readout.dataset.state).toBe("live");
    const value = valueSlot(readout);
    expect(value.className).toContain("font-mono");
    expect(value.className).toContain("tabular-nums");
    expect(value.className).toContain("text-right");
    // Text extraction reads "2.84 px" with a no-break space; the visible gap is the .u margin.
    expect(value.textContent).toBe(`2.84${NBSP}px`);
    expect(within(value).getByText("px").className).toContain("text-fg-secondary");
    expect(meta(readout)).toBe(`classical · 38 stars · 0.6${NNBSP}s`);
  });

  it("live: a numeric n renders as n = 38, and the minus is U+2212", () => {
    render(<Readout label="Sensor" value={-12.4} unit="°C" format={fixed(1)} state="live" n={38} />);
    const readout = group("Sensor");
    expect(valueSlot(readout).textContent).toBe(`\u221212.4${NBSP}°C`);
    expect(meta(readout)).toBe("n = 38");
  });

  it("live: mono digit groups use U+00A0, and unspaced units get no gap", () => {
    const { rerender } = render(<Readout label="Focuser" value={12450} unit="steps" format={fixed(0)} state="live" />);
    expect(valueSlot(group("Focuser")).textContent).toBe(`12${NBSP}450${NBSP}steps`);
    rerender(<Readout label="Focuser" value={3.12} unit="″" format={fixed(2)} state="live" />);
    expect(valueSlot(group("Focuser")).textContent).toBe("3.12″");
  });

  it("live without a finite value renders as unknown, never 0", () => {
    render(<Readout label="Stars" value={null} format={fixed(0)} state="live" />);
    const readout = group("Stars");
    expect(readout.dataset.state).toBe("unknown");
    expect(within(readout).getByRole("img", { name: "no data" }).textContent).toBe(DASH);
    expect(readout.textContent).not.toContain("0");
  });

  it("stale: — in the value slot, a Stale chip, and the last value only in meta", () => {
    render(<Readout label="HFR" value={2.41} lastKnown={2.41} unit="px" format={fixed(2)} state="stale" age={6_000} />);
    const readout = group("HFR");
    expect(readout.dataset.state).toBe("stale");
    expect(within(valueSlot(readout)).getByRole("img", { name: "no data" })).toBeTruthy();
    expect(valueSlot(readout).textContent).toBe(DASH);
    expect(readout.querySelector("[data-slot=status-chip]")?.textContent).toBe("Stale");
    expect(meta(readout)).toBe(`last 2.41${NNBSP}px · 6${NNBSP}s ago`);
    const last = readout.querySelector<HTMLElement>("[data-slot=last-known]")!;
    expect(last.className).toContain("decoration-dashed");
  });

  it("stale says so when the age or the last value is missing", () => {
    render(<Readout label="HFR" value={null} format={fixed(2)} state="stale" />);
    expect(meta(group("HFR"))).toBe("no earlier value · age unknown");
  });

  it("unknown: — with aria-label 'no data', and an optional reason", () => {
    render(<Readout label="HFR" value={null} unit="px" format={fixed(2)} state="unknown" reason="Not analysed" />);
    const readout = group("HFR");
    const dash = within(readout).getByRole("img", { name: "no data" });
    expect(dash.getAttribute("aria-label")).toBe("no data");
    expect(dash.textContent).toBe(DASH);
    expect(meta(readout)).toBe("Not analysed");
  });

  it("unknown ignores a stray value", () => {
    render(<Readout label="HFR" value={0} format={fixed(2)} state="unknown" />);
    expect(valueSlot(group("HFR")).textContent).toBe(DASH);
  });

  it("unavailable: — with 'Analysis unavailable' and the daemon's reason", () => {
    render(<Readout label="HFR" value={0} unit="px" format={fixed(2)} state="unavailable" reason="preview JPEG is not measured" />);
    const readout = group("HFR");
    expect(valueSlot(readout).textContent).toBe(DASH);
    expect(meta(readout)).toBe("Analysis unavailable: preview JPEG is not measured");
  });

  it("unavailable without a reason says none was reported", () => {
    render(<Readout label="HFR" value={null} format={fixed(2)} state="unavailable" />);
    expect(meta(group("HFR"))).toBe("Analysis unavailable: no reason reported");
  });

  it("unsupported: the written reason in fg-tertiary, never a dash alone", () => {
    render(<Readout label="Sensor" value={null} format={fixed(1)} state="unsupported" reason="Not supported by this camera driver" />);
    const readout = group("Sensor");
    const value = valueSlot(readout);
    expect(value.textContent).toBe("Not supported by this camera driver");
    expect(value.textContent).not.toContain(DASH);
    expect(within(value).getByText("Not supported by this camera driver").className).toContain("text-fg-tertiary");
  });

  it("estimate: an est. tag and a hatched progress bar", () => {
    render(<Readout label="Elapsed" value={42} unit="s" format={fixed(0)} state="estimate" progress={{ value: 42, max: 120 }} />);
    const readout = group("Elapsed");
    expect(readout.dataset.state).toBe("estimate");
    expect(readout.querySelector("[data-slot=estimate-tag]")?.textContent).toBe("est.");
    const bar = within(readout).getByRole("progressbar", { name: "Elapsed, estimated progress" });
    expect(bar.getAttribute("aria-valuenow")).toBe("42");
    expect(bar.getAttribute("aria-valuemax")).toBe("120");
    expect(bar.getAttribute("aria-valuetext")).toBe(`est. 42 of 120${NNBSP}s`);
    expect(bar.querySelector("pattern")).toBeTruthy();
  });

  it("applies the size scale to the value", () => {
    render(<Readout label="HFR" value={2.84} format={fixed(2)} state="live" size="xl" />);
    expect(valueSlot(group("HFR")).className).toContain("text-readout-lg");
  });
});
