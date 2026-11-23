import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { cn } from "./utils";

describe("cn", () => {
  it("keeps a project font size next to a token colour", () => {
    expect(cn("text-micro", "text-fg")).toBe("text-micro text-fg");
    expect(cn("text-readout-lg", "text-status-caution")).toBe("text-readout-lg text-status-caution");
    expect(cn("text-md", "text-fg-secondary")).toBe("text-md text-fg-secondary");
  });

  it("lets a later size or colour replace an earlier one", () => {
    expect(cn("text-sm", "text-micro")).toBe("text-micro");
    expect(cn("text-fg", "text-fg-secondary")).toBe("text-fg-secondary");
    expect(cn("rounded-lg", "rounded-sm")).toBe("rounded-sm");
  });

  it("knows every size the theme defines", () => {
    const theme = readFileSync(new URL("../styles/theme.css", import.meta.url), "utf8");
    // Size names only: skip the --text-<size>--line-height style sub-properties.
    const sizes = [...theme.matchAll(/--text-([a-z]+(?:-[a-z]+)*):\s/g)].map((m) => m[1]);
    expect(sizes.length).toBeGreaterThan(0);
    for (const size of sizes) expect(cn(`text-${size}`, "text-fg")).toBe(`text-${size} text-fg`);
  });
});
