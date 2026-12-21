import { expect, test } from "@playwright/test";
import { channelMax } from "./fixtures/png";

import { analysisUnavailableFeed, installScenario, r50Scenario, streamFrames } from "./fixtures/scenarios";

test("Timeline shows a hatched estimate and exposes its details", async ({ page }) => {
  const scenario = r50Scenario({ activity: "exposing", progress: 0.3, exposureS: 300 });
  await installScenario(page, scenario);
  await page.goto("/observe");
  const timeline = page.getByRole("group", { name: "Session timeline" });
  await expect(timeline.locator("[data-estimated=true]")).toBeVisible();
  await timeline.getByRole("button", { name: /Exposing/ }).press("Enter");
  await expect(page.getByRole("region", { name: "Timeline event details" })).toContainText("Exposing · est.");
  const follow = page.getByRole("button", { name: "Follow" });
  await follow.click();
  await expect(follow).toHaveAttribute("aria-pressed", "false");
});

test("Preview trends show gaps and viewer failures reach Activity", async ({ page }) => {
  await installScenario(page, r50Scenario());
  await streamFrames(page);
  await analysisUnavailableFeed(page);
  await page.goto("/observe?__crash=viewer");
  await expect(page.getByRole("button", { name: "Reload pane" })).toBeVisible();
  await page.getByRole("tab", { name: "Activity", exact: true }).click();
  const log = page.getByRole("table", { name: "Activity since page load" });
  await expect(log).toContainText("Viewer failed to render");
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Export JSON" }).click();
  expect((await download).suggestedFilename()).toMatch(/^achernar-activity.+\.json$/);
  await page.getByRole("button", { name: "Reload pane" }).click();
  await page.getByRole("tab", { name: "Trends", exact: true }).click();
  await expect(page.locator("[data-slot=observe-trends]")).toContainText("Not measured: preview format");
  await expect(page.getByRole("img", { name: "Preview frames per second, last 15 minutes" })).toBeVisible();
  await expect(page.getByRole("img", { name: /Classical HFR/ })).toHaveCount(0);
});

test("Tablet history opens in a drawer and compact landscape hides it", async ({ page }) => {
  await page.setViewportSize({ width: 780, height: 760 });
  await installScenario(page, r50Scenario());
  await page.goto("/observe");
  await page.getByRole("button", { name: "Timeline", exact: true }).click();
  await expect(page.getByRole("dialog", { name: "Observe history" })).toBeVisible();
  await page
    .getByRole("dialog", { name: "Observe history" })
    .getByRole("button", { name: "Close", exact: true })
    .click();
  await page.setViewportSize({ width: 780, height: 360 });
  await expect(page.getByRole("button", { name: "Timeline", exact: true })).toHaveCount(0);
});

test("S8 · Night FPS chart stays bright red under the Night dimmer", async ({ page }) => {
  await page.addInitScript(() =>
    localStorage.setItem(
      "achernar.prefs.v1",
      JSON.stringify({
        theme: "night",
        nightLevel: 1,
        nightCalibrated: true,
      }),
    ),
  );
  await installScenario(page, r50Scenario());
  await streamFrames(page);
  await page.goto("/observe");
  await page.getByRole("tab", { name: "Trends", exact: true }).click();
  const plot = page.getByRole("img", { name: "Preview frames per second, last 15 minutes" });
  await expect(plot).toBeVisible();
  // Wait for the FPS sampler to produce a series point before inspecting pixels.
  const canvas = plot.locator("canvas");
  await expect
    .poll(async () =>
      canvas.evaluate((el: HTMLCanvasElement) => {
        const ctx = el.getContext("2d")!;
        const pixels = ctx.getImageData(0, 0, el.width, el.height).data;
        let brightRed = 0;
        let other = 0;
        for (let i = 0; i < pixels.length; i += 4) {
          if (pixels[i] >= 240 && pixels[i + 3] >= 200) brightRed++;
          other = Math.max(other, pixels[i + 1], pixels[i + 2]);
        }
        return other === 0 ? brightRed : 0;
      }),
    )
    .toBeGreaterThan(0);
  expect(channelMax(await page.screenshot())).toMatchObject({ g: 0, b: 0 });
});
