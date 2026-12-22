import { writeFile } from "node:fs/promises";
import { expect, test, type Page } from "@playwright/test";
import { cocFixture } from "./fixtures/coc";
import { enterDocumentFullscreen, expectDocumentFullscreen, expectNightSurface, seedNight } from "./fixtures/night";
import { channelMax } from "./fixtures/png";
import { installScenario, r50Scenario, streamFrames } from "./fixtures/scenarios";
import { equipmentFixture, mockLabeler, visualObservingSite, visualTonightTarget, workspaceRoutes } from "./fixtures/visual-workspaces";

test.describe.configure({ mode: "parallel" });

async function openWorkspace(page: Page, route: (typeof workspaceRoutes)[number]) {
  const preview = route.path.startsWith("/observe") || route.path === "/overview";
  if (route.path.startsWith("/intelligence")) {
    const { scenario, sample } = cocFixture(true);
    await installScenario(page, scenario);
    await page.clock.setFixedTime(new Date(sample.source_timestamp * 1000));
  } else if (route.path === "/label/coc") {
    await mockLabeler(page);
  } else {
    await installScenario(page, preview ? r50Scenario({ focuser: true }) : equipmentFixture());
  }
  if (preview) await streamFrames(page);
  if (route.path === "/plan") await visualObservingSite(page);
  await page.goto(route.path);
  await expect(page.locator(route.ready).first()).toBeVisible();
  if (route.path === "/plan") await visualTonightTarget(page);
  if (route.path.startsWith("/observe")) {
    await expect(page.locator('[data-slot="image-viewport"]')).toHaveAttribute("data-state", "receiving");
  }
  if (route.path.startsWith("/equipment")) await expect(page.locator("[data-device]")).toHaveCount(7);
  if (route.path === "/intelligence/cloud") {
    const panel = page.getByRole("region", { name: "Cloud model local validation" });
    await panel.getByRole("button", { name: "Show prediction" }).click();
    await expect(panel.getByRole("img", { name: "Uncalibrated COC segmentation overlay" })).toBeVisible();
  }
}

for (const route of workspaceRoutes) {
  for (const level of [1, 0.4] as const) {
    test(`${route.name} · Night ${level} · windowed and document fullscreen`, async ({ page }) => {
      await page.setViewportSize({ width: 1180, height: 760 });
      await seedNight(page, level);
      await openWorkspace(page, route);
      await test.step("Windowed", async () => {
        expect(await page.evaluate(() => document.fullscreenElement === null)).toBe(true);
        await expectNightSurface(page, `${route.name} windowed`, level);
      });
      await test.step("Document fullscreen", async () => {
        if (route.path === "/overview") {
          await page.getByRole("button", { name: "Theme and dimmer" }).click();
          await page.getByRole("button", { name: "Enter fullscreen" }).click();
          await expectDocumentFullscreen(page);
          // This popover must remain usable and red in genuine fullscreen.
          await expect(page.getByRole("button", { name: "Exit fullscreen" })).toBeVisible();
          await expectNightSurface(page, "Theme popover in fullscreen", level);
          await page.getByRole("button", { name: "Theme and dimmer" }).click();
          await expectDocumentFullscreen(page);
        } else {
          await enterDocumentFullscreen(page);
        }
        if (route.path !== "/label/coc") await expect(page.locator('[data-slot="stop-motion"]').first()).toBeEnabled();
        await expectNightSurface(page, `${route.name} fullscreen`, level);
      });
      if (route.path === "/intelligence/cloud") {
        // Radix portals deliberately mount outside the workspace subtree.
        await page.getByRole("combobox", { name: "View", exact: true }).click();
        await expect(page.getByRole("option", { name: "Wide-field lens sky" })).toBeVisible();
        await expectNightSurface(page, "Cloud View select in fullscreen", level);
      }
    });
  }
}

// This case intentionally intercepts the entry script to sample the bootstrap.
const uncached = test.extend({ serviceWorkers: "block" });
uncached("Night reload has a black first paint before the application loads", async ({ page }) => {
  await installScenario(page, r50Scenario());
  await page.goto("/overview");
  await expect(page.locator('[data-slot="overview"]')).toBeVisible();
  await page.evaluate(() => {
    localStorage.setItem(
      "achernar.prefs.v1",
      JSON.stringify({ theme: "night", nightLevel: 0.4, nightCalibrated: true }),
    );
  });

  // Delay the application entry while the production HTML and stylesheet
  // paint normally. Sample the application's bootstrap while its DOM remains
  // unchanged after Chromium's measured first paint.
  let release!: () => void;
  const appEntry = new Promise<void>((resolve) => {
    release = resolve;
  });
  await page.route(/\/assets\/index-[^/]+\.js$/, async (route) => {
    await appEntry;
    await route.continue();
  });
  try {
    await page.reload({ waitUntil: "commit" });
    await expect.poll(() => page.evaluate(() => performance.getEntriesByName("first-paint").length)).toBe(1);
    await expect(page.locator("html")).toHaveAttribute("data-theme", "night");
    await expect(page.locator("#root")).toBeEmpty();
    const screenshotPath = test.info().outputPath("night-reload-first-paint.png");
    const screenshot = await page.screenshot({ path: screenshotPath });
    const timing = await page.evaluate(() => ({
      firstPaintMs: performance.getEntriesByName("first-paint")[0].startTime,
      screenshotCompletedMs: performance.now(),
      applicationMounted: document.getElementById("root")?.hasChildNodes() ?? false,
    }));
    expect(timing.applicationMounted).toBe(false);
    await test.info().attach("Night reload first-paint sample", { path: screenshotPath, contentType: "image/png" });
    const timingPath = test.info().outputPath("night-reload-paint-timing.json");
    await writeFile(timingPath, JSON.stringify(timing, null, 2) + "\n");
    await test.info().attach("Night reload paint timestamps", {
      path: timingPath,
      contentType: "application/json",
    });
    const { r, g, b } = channelMax(screenshot);
    expect({ r, g, b }).toEqual({ r: 0, g: 0, b: 0 });
  } finally {
    release();
  }
  await expect(page.locator('[data-slot="overview"]')).toBeVisible();
});

test("Night serves red cursor sprites and suppresses the native context menu", async ({ page }) => {
  await seedNight(page, 0.4);
  await installScenario(page, r50Scenario());
  await page.goto("/overview");
  await expect(page.locator('[data-slot="overview"]')).toBeVisible();
  const nav = page.getByRole("link", { name: "Achernar, home" });
  await expect(page.locator("html")).toHaveCSS("cursor", /\/night-cursors\/default\.png/);
  await expect(nav).toHaveCSS("cursor", /\/night-cursors\/pointer\.png/);
  for (const name of ["default", "pointer", "text", "crosshair", "grab", "resize-horizontal", "resize-vertical"]) {
    const response = await page.request.get(`/night-cursors/${name}.png`);
    expect(response.ok(), `${name} cursor loaded`).toBe(true);
    const { r, g, b } = channelMax(await response.body());
    expect({ g, b }, `${name} cursor pixels`).toEqual({ g: 0, b: 0 });
    expect(r).toBeGreaterThan(0);
  }

  await page.evaluate(() => {
    window.addEventListener(
      "contextmenu",
      (event) => {
        document.documentElement.dataset.contextMenuTest = String(event.isTrusted && event.defaultPrevented);
      },
      { once: true },
    );
  });
  await nav.click({ button: "right" });
  await expect(page.locator("html")).toHaveAttribute("data-context-menu-test", "true");
});
