import { expect, test } from "@playwright/test";
import { seedNight } from "./fixtures/night";

test.use({ timezoneId: "America/New_York" });

const nightStart = new Date("2026-12-21T23:30:00Z");

test("Tonight opens in a fresh offline tab, using a site saved in Settings", async ({ context, page }) => {
  test.setTimeout(45_000);
  await page.goto("/settings");
  const site = page.locator('[data-slot="site-settings"]');
  await site.getByLabel("Latitude (°)").fill("36.073");
  await site.getByLabel("Longitude (°)").fill("-79.792");
  await site.getByLabel("Elevation (m)").fill("250");
  await site.getByRole("button", { name: "Save site" }).click();
  await expect(site.getByRole("status")).toHaveText("Site saved.");
  await expect.poll(() => page.evaluate(() => navigator.serviceWorker.controller?.state), { timeout: 15_000 }).toBe("activated");
  const cached = await page.evaluate(async () => {
    const keys = (await caches.keys()).filter((key) => key.startsWith("achernar-offline-plan:"));
    return (await Promise.all(keys.map(async (key) => (await (await caches.open(key)).keys()).map((request) => new URL(request.url).pathname)))).flat();
  });
  expect(cached.some((path) => /\/assets\/PlanPage-.+\.js$/.test(path))).toBe(true);
  expect(cached.some((path) => /\/assets\/SettingsPage-.+\.js$/.test(path))).toBe(true);
  expect(cached.some((path) => /\.(woff2|woff)$/.test(path))).toBe(true);
  expect(cached.filter((path) => /\/(api|ws)(\/|$)/.test(path))).toEqual([]);

  await context.setOffline(true);
  try {
    const offline = await context.newPage();
    await offline.clock.setFixedTime(nightStart);
    const navigation = await offline.goto("/plan");
    expect(navigation?.fromServiceWorker()).toBe(true);
    expect(await offline.evaluate(() => navigator.onLine)).toBe(false);
    const chart = offline.locator('[data-slot="tonight-chart"]');
    await expect(chart).toBeVisible();
    await expect(chart.locator('[data-curve="moon"]')).toBeAttached();
    await expect(chart.locator("[data-now]")).toBeAttached();
    await expect(chart).toContainText("UTC");
    await expect(chart).toContainText("Local");
    await expect(offline.locator('[data-slot="moon-now"]')).toContainText("illuminated");

    await offline.getByRole("combobox", { name: "Catalogue target" }).click();
    await offline.getByRole("option", { name: /Andromeda Galaxy/ }).click();
    await expect(chart.getByRole("img")).toHaveAccessibleName(/Andromeda Galaxy/);
    await offline.getByLabel("Right ascension (h)").fill("5.588");
    await offline.getByLabel("Declination (°)").fill("-5.39");
    await offline.getByRole("button", { name: "Plot target" }).click();
    await expect(chart.getByRole("img")).toHaveAccessibleName(/Custom target/);

    const settingsNavigation = await offline.goto("/settings#site");
    expect(settingsNavigation?.fromServiceWorker()).toBe(true);
    await expect(offline.getByLabel("Longitude (°)")).toHaveValue("-79.792");
  } finally {
    await context.setOffline(false);
  }
});

test("Night uses manual site entry without offering the device location prompt", async ({ page }) => {
  await seedNight(page, 0.4);
  await page.goto("/plan");
  await page.getByRole("link", { name: "Open site settings" }).click();
  const site = page.locator('[data-slot="site-settings"]');
  await expect(site.getByRole("button", { name: /use this device/i })).toHaveCount(0);
  await site.getByLabel("Latitude (°)").fill("91");
  await site.getByRole("button", { name: "Save site" }).click();
  await expect(site.getByLabel("Latitude (°)")).toHaveAttribute("aria-invalid", "true");
  expect(await page.evaluate(() => localStorage.getItem("achernar.observing-site.v1"))).toBeNull();
});

test.describe("Coarse Night controls", () => {
  test.use({ isMobile: true, hasTouch: true, viewport: { width: 390, height: 844 } });

  test("the Night keypad opens for the first time offline", async ({ context, page }) => {
    await seedNight(page, 0.4);
    await page.goto("/settings");
    const latitude = page.getByLabel("Latitude (°)");
    await expect(latitude).toBeVisible();
    await expect.poll(() => page.evaluate(() => navigator.serviceWorker.controller?.state), { timeout: 15_000 }).toBe("activated");
    await context.setOffline(true);
    try {
      await latitude.click();
      const keypad = page.getByRole("dialog", { name: /Latitude/ });
      await expect(keypad).toBeVisible();
      await keypad.getByRole("button", { name: "3", exact: true }).click();
      await keypad.getByRole("button", { name: "6", exact: true }).click();
      await keypad.getByRole("button", { name: "Apply" }).click();
      await expect(latitude).toHaveValue("36");
    } finally {
      await context.setOffline(false);
    }
  });
});
