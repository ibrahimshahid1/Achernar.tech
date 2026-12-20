import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";
import { analysisUnavailableFeed, installScenario, r50Scenario, streamFrames } from "./fixtures/scenarios";

/*
 * axe-core on /observe (redesign plan 9.1 M4 row, 9.4): 0 violations of the
 * WCAG 2.0, 2.1 and 2.2 A and AA rules in Graphite and Daylight. Night runs
 * every rule except colour contrast: it is an opt-in, non-conforming mode
 * (plan 3.4), held to AA at dimmer 100% by tokens.contrast.test.ts instead.
 * /legacy is excluded from every automated UI gate (plan 8.4 rule 7).
 */

const TAGS = ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"];

async function setup(page: Page, theme: "graphite" | "daylight" | "night", url: string) {
  await page.addInitScript((t) => localStorage.setItem("achernar.prefs.v1", JSON.stringify({ theme: t, nightCalibrated: true })), theme);
  await streamFrames(page);
  await analysisUnavailableFeed(page);
  await installScenario(page, r50Scenario());
  await page.goto(url);
  await expect(page.locator("[data-slot='image-viewport']")).toHaveAttribute("data-state", "receiving", { timeout: 15_000 });
}

function summary(violations: Awaited<ReturnType<AxeBuilder["analyze"]>>["violations"]) {
  return violations.map((v) => `${v.id} (${v.impact}): ${v.nodes.map((n) => n.target.join(" ")).join(" | ")}`);
}

for (const theme of ["graphite", "daylight"] as const) {
  for (const [name, url] of [["Live, Camera tab", "/observe?panel=camera"], ["Live, Capture tab", "/observe?panel=capture"], ["Display", "/observe?panel=display"], ["Quality", "/observe?panel=quality"], ["Focus", "/observe/focus?panel=focus"]] as const) {
    test(`${theme}: ${name} has no WCAG A/AA violations`, async ({ page }) => {
      await setup(page, theme, url);
      if (name === "Display" || name === "Quality") await expect(page.locator(`[data-slot="${name.toLowerCase()}-tab"]`)).toBeVisible();
      const result = await new AxeBuilder({ page }).withTags(TAGS).analyze();
      expect(summary(result.violations)).toEqual([]);
    });
  }
}

test("night: Observe has no violations apart from colour contrast", async ({ page }) => {
  await setup(page, "night", "/observe?panel=camera");
  const result = await new AxeBuilder({ page }).withTags(TAGS).disableRules(["color-contrast"]).analyze();
  expect(summary(result.violations)).toEqual([]);
});
