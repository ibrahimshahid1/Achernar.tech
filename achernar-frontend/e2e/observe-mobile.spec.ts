import { expect, test } from "@playwright/test";
import { installScenario, r50Scenario, streamFrames } from "./fixtures/scenarios";

test("S9 · phone has inline Observe panels, camera settings and reachable capture controls", async ({ browser }) => {
  const page = await browser.newPage({ viewport: { width: 360, height: 780 }, isMobile: true, hasTouch: true });
  const rig = r50Scenario();
  const control = await installScenario(page, rig);
  await streamFrames(page);
  await page.goto("/observe");
  const phone = page.locator('[data-slot="observe-phone"]');
  const actions = page.getByRole("group", { name: "Camera actions" });
  await expect(phone.getByRole("tab", { name: "Camera" })).toBeVisible();
  await expect(actions.getByRole("button", { name: "Stop live view" })).toBeEnabled();
  await expect(actions.getByRole("button", { name: /Capture ·/ })).toBeInViewport();
  await phone.getByRole("button", { name: "Camera settings" }).tap();
  const settings = page.getByRole("dialog", { name: "Camera settings" });
  await expect(settings.getByRole("heading", { name: "Live view" })).toBeVisible();
  await settings.getByRole("button", { name: "Done" }).tap();
  await expect(settings).toBeHidden();
  await phone.getByRole("tab", { name: "Capture" }).tap();
  await expect(phone.getByRole("heading", { name: "Capture", exact: true })).toBeVisible();
  await expect(actions.getByRole("button", { name: /Capture ·/ })).toBeInViewport();
  await expect(actions.getByRole("button", { name: /Capture ·/ })).toBeEnabled();
  await actions.getByRole("button", { name: /Capture ·/ }).tap();
  await expect.poll(() => control.sent.filter((c) => c.action === "camera.capture").length).toBe(1);
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBe(360);
  await page.close();
});

test("S9 · landscape immersive navigation and Stop survive rotation", async ({ browser }) => {
  const page = await browser.newPage({ viewport: { width: 780, height: 360 }, isMobile: true, hasTouch: true });
  await installScenario(page, r50Scenario({ focuser: true }));
  await streamFrames(page);
  await page.goto("/observe");
  const app = page.locator('[data-shell="app"]');
  await expect(app).toHaveAttribute("data-immersive", "true");
  await expect(page.locator('[data-slot="floating-stop"] button')).toBeInViewport();
  await expect(page.locator('[data-slot="status-bar"]')).toHaveCount(0);
  await page.getByRole("button", { name: "Navigation", exact: true }).tap();
  await expect(page.locator('[data-shell-nav="sheet"]')).toBeVisible();
  await page.keyboard.press("Escape");
  await page.setViewportSize({ width: 360, height: 780 });
  await expect(app).not.toHaveAttribute("data-immersive", "true");
  await expect(page.locator('[data-shell-nav="bottom"]')).toBeVisible();
  await expect(page.getByRole("group", { name: "Camera actions" })).toBeInViewport();
  await page.close();
});
