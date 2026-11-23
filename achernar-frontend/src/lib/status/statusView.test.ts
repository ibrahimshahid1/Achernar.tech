import { describe, expect, it } from "vitest";
import type { StatusChipProps } from "@/components/instrument/StatusChip";
import { epochMs, isBannedBareLabel, statusText, withReason, type StatusView } from "./statusView";

describe("StatusView", () => {
  it("spreads straight into StatusChip props", () => {
    const view: StatusView = { level: "serious", label: "Lost: timed out", since: 1, action: "reconnect" };
    // A compile-time check: tsc fails here if the shapes drift apart.
    const props: StatusChipProps = { ...view };
    expect(props.label).toBe("Lost: timed out");
  });

  it.each<[string, StatusView, number | undefined, string]>([
    ["label only", { level: "off", label: "Disconnected" }, undefined, "Disconnected"],
    ["detail", { level: "normal", label: "Valid", detail: "38 stars used" }, undefined, "Valid · 38 stars used"],
    ["empty detail is dropped", { level: "normal", label: "Valid", detail: "" }, undefined, "Valid"],
    ["age", { level: "caution", label: "Stale", age: 6_000 }, undefined, "Stale · 6 s"],
    ["since with a clock", { level: "serious", label: "Lost", since: 1_000 }, 13_000, "Lost · 12 s"],
    ["since without a clock", { level: "serious", label: "Lost", since: 1_000 }, undefined, "Lost"],
    ["age wins over since", { level: "normal", label: "Live", age: 400, since: 0 }, 99_000, "Live · 0.4 s"],
    ["detail then age", { level: "off", label: "Disconnected", detail: "last error: x", age: 2_000 }, undefined, "Disconnected · last error: x · 2 s"],
  ])("statusText: %s", (_name, view, now, text) => {
    expect(statusText(view, now)).toBe(text);
  });

  it.each<[string, boolean]>([
    ["nominal", true],
    ["NOMINAL", true],
    [" Running ", true],
    ["streaming", true],
    ["Online", true],
    ["offline", true],
    ["Active", true],
    ["ready", true],
    ["OK", true],
    ["Live view on", false],
    ["Ready (shadow)", false],
    ["Autofocus running", false],
  ])("isBannedBareLabel(%j) is %s", (label, banned) => {
    expect(isBannedBareLabel(label)).toBe(banned);
  });

  it("parses daemon timestamps", () => {
    expect(epochMs("2026-11-23T03:42:10Z")).toBe(Date.UTC(2026, 10, 23, 3, 42, 10));
    expect(epochMs(null)).toBeNull();
    expect(epochMs("not a time")).toBeNull();
  });

  it("joins a reason or falls back", () => {
    expect(withReason("Failed", " refused ")).toBe("Failed: refused");
    expect(withReason("Failed", "  ")).toBe("Failed");
    expect(withReason("Error", null, "Camera error")).toBe("Camera error");
  });
});
