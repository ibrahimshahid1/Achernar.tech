import { expect, type Locator } from "@playwright/test";
import { test } from "./fixtures/scenarioTheme";
import { installScenario, r50Scenario, streamFrames } from "./fixtures/scenarios";

test.use({ isMobile: true, hasTouch: true });

async function expectTouchTarget(target: Locator, size: number, name: string) {
  await expect(target).toBeInViewport();
  await expect.poll(() => target.evaluate((element, requiredSize) => {
    const bounds = element.getBoundingClientRect();
    const x = bounds.x + bounds.width / 2;
    const y = bounds.y + bounds.height / 2;
    if (bounds.width < requiredSize || bounds.height < requiredSize) return [`${bounds.width}×${bounds.height} px element`];
    // Chromium can round a half-pixel at an exclusive edge into its neighbor.
    // Check the DOM size, then sample one CSS pixel inside the required box.
    const radius = requiredSize / 2 - 1;
    return [[-radius, 0], [radius, 0], [0, -radius], [0, radius]].flatMap(([dx, dy]) => {
      const hit = document.elementFromPoint(x + dx, y + dy);
      if (hit && element.contains(hit)) return [];
      const blocking = hit?.closest("[data-slot]")?.getAttribute("data-slot") ?? hit?.localName ?? "viewport edge";
      return [`${x + dx},${y + dy}: ${blocking} (${bounds.width}×${bounds.height} px element)`];
    });
  }, size), `${name} has an effective ${size}×${size} px touch target`).toEqual([]);
}

test("S9 · phone has inline Observe panels, camera settings and reachable capture controls", async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 780 });
  const rig = r50Scenario();
  const control = await installScenario(page, rig);
  await streamFrames(page);
  await page.goto("/observe");
  const phone = page.locator('[data-slot="observe-phone"]');
  const actions = page.getByRole("group", { name: "Camera actions" });
  await expect(phone.getByRole("tab", { name: "Camera" })).toBeVisible();
  await expect(actions.getByRole("button", { name: "Stop live view" })).toBeEnabled();
  await expect(actions.getByRole("button", { name: /Capture ·/ })).toBeInViewport();
  for (const action of await actions.getByRole("button").all()) {
    const box = await action.boundingBox();
    expect(box?.width).toBeGreaterThanOrEqual(44);
    expect(box?.height).toBeGreaterThanOrEqual(44);
  }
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
});

test("S9 · landscape immersive navigation and Stop survive rotation", async ({ page }) => {
  await page.setViewportSize({ width: 780, height: 360 });
  await installScenario(page, r50Scenario({ focuser: true }));
  await streamFrames(page);
  await page.goto("/observe");
  const app = page.locator('[data-shell="app"]');
  await expect(app).toHaveAttribute("data-immersive", "true");
  await expect(page.locator('[data-slot="floating-stop"] button')).toBeInViewport();
  await expectTouchTarget(page.getByRole("button", { name: /^Stop motion/ }), 48, "Immersive Stop");
  await expect(page.locator('[data-slot="status-bar"]')).toHaveCount(0);
  await page.getByRole("button", { name: "Navigation", exact: true }).tap();
  await expect(page.locator('[data-shell-nav="sheet"]')).toBeVisible();
  await page.keyboard.press("Escape");
  await page.setViewportSize({ width: 360, height: 780 });
  await expect(app).not.toHaveAttribute("data-immersive", "true");
  await expect(page.locator('[data-shell-nav="bottom"]')).toBeVisible();
  await expect(page.getByRole("group", { name: "Camera actions" })).toBeInViewport();
});

test("S9 · header controls provide effective touch targets at compact and rail widths", async ({ page }) => {
  await installScenario(page, r50Scenario({ focuser: true }));
  const stop = page.getByRole("button", { name: /^Stop motion/ });
  const sizes = [
    { width: 320, height: 780, path: "/observe" },
    { width: 360, height: 780 },
    { width: 840, height: 780 },
    { width: 320, height: 360, path: "/overview" },
  ];
  for (const { width, height, path } of sizes) {
    await page.setViewportSize({ width, height });
    if (path) await page.goto(path);
    expect(await page.evaluate(() => matchMedia("(pointer: coarse)").matches)).toBe(true);
    await expect(stop).toBeEnabled();
    const size = `${width}×${height}`;
    await expectTouchTarget(stop, 48, `Stop at ${size}`);
    const header = page.locator('[data-slot="shell-header"]');
    await expect(header.getByRole("button", { name: /^Select relay rig/ })).toBeVisible();
    await expect(header.getByRole("button", { name: "Night", exact: true })).toBeVisible();
    if (path === "/overview") await expect(header.getByRole("button", { name: "More actions" })).toBeVisible();
    for (const control of await header.getByRole("button").or(header.getByRole("link")).all()) {
      const name = await control.getAttribute("aria-label") ?? (await control.textContent())?.trim() ?? "Header control";
      await expectTouchTarget(control, 44, `${name} at ${size}`);
    }
    await expect.poll(() => stop.evaluate((element) => {
      const box = element.getBoundingClientRect();
      const neighbors = [...(element.closest("header")?.querySelectorAll("button, a[href]") ?? [])];
      const distances = neighbors.filter((control) => control !== element).flatMap((control) => {
        const rect = control.getBoundingClientRect();
        if (rect.width === 0 || rect.height === 0 || rect.bottom <= box.top || rect.top >= box.bottom) return [];
        return [Math.max(rect.left - box.right, box.left - rect.right)];
      });
      return Math.min(...distances);
    }), `Stop clearance at ${size}`).toBeGreaterThanOrEqual(8);
  }
});

test("S9 · a 780 px tablet opens the Observe inspector as a Sheet", async ({ page }) => {
  await page.setViewportSize({ width: 780, height: 760 });
  await installScenario(page, r50Scenario({ focuser: true }));
  await page.goto("/observe");
  const inspector = page.getByRole("dialog", { name: "Inspector" });
  await expect(inspector).toHaveCount(0);
  await page.getByRole("button", { name: "Inspector", exact: true }).tap();
  await expect(inspector.getByRole("tab", { name: "Camera" })).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(inspector).toBeHidden();
  await expect(page.getByRole("button", { name: /^Stop motion/ })).toBeInViewport();
});
