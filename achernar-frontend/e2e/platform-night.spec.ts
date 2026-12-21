import { expect, test } from "@playwright/test";
import { seedNight } from "./fixtures/night";
import { channelMax } from "./fixtures/png";
import { installScenario, r50Scenario } from "./fixtures/scenarios";

test("Night media color matrix changes actual canvas pixels on a nested route", async ({ page }) => {
  await seedNight(page, 1);
  await page.goto("/settings");
  await expect(page.getByRole("heading", { name: "Appearance" })).toBeVisible();
  await page.evaluate(() => {
    // Test the filter in isolation so a guard that only removes green and
    // blue can't hide an SVG reference failure on this completely green input.
    const guard = document.getElementById("night-guard");
    guard?.style.setProperty("display", "none", "important");
    const canvas = document.createElement("canvas");
    canvas.id = "night-platform-media";
    canvas.width = canvas.height = 48;
    canvas.style.cssText = "position:fixed;top:40px;left:40px;z-index:9999";
    const context = canvas.getContext("2d")!;
    context.fillStyle = "#00ff00";
    context.fillRect(0, 0, 48, 48);
    document.body.append(canvas);
  });
  const px = channelMax(await page.locator("#night-platform-media").screenshot());
  expect({ g: px.g, b: px.b }).toEqual({ g: 0, b: 0 });
  expect(px.r).toBeGreaterThan(160);
  expect(px.r).toBeLessThan(205);
});

test("standalone manifest serves both install icon sizes", async ({ page }) => {
  await page.goto("/settings");
  const manifestUrl = await page.locator('link[rel="manifest"]').getAttribute("href");
  expect(manifestUrl).toBe("/manifest.webmanifest");
  const response = await page.request.get(manifestUrl!);
  expect(response.ok()).toBe(true);
  const manifest = await response.json();
  expect(manifest).toMatchObject({ name: "Achernar", display: "standalone", start_url: "/", background_color: "#000000" });
  const icons = await page.evaluate(async (sources: string[]) =>
    Promise.all(sources.map(async (source) => {
      const image = new Image();
      image.src = source;
      await image.decode();
      return [image.naturalWidth, image.naturalHeight];
    })), manifest.icons.map(({ src }: { src: string }) => src));
  expect(icons).toEqual([[192, 192], [512, 512]]);
});

test("install prompt survives navigation and stays deferred until leaving Night", async ({ page }) => {
  await seedNight(page, 1);
  await page.goto("/overview");
  await expect(page.locator('[data-shell="app"]')).toBeVisible();
  await page.evaluate(() => {
    const event = new Event("beforeinstallprompt", { cancelable: true });
    Object.assign(event, {
      prompt: async () => sessionStorage.setItem("test-install-prompt", "invoked"),
      userChoice: Promise.resolve({ outcome: "dismissed" }),
    });
    window.dispatchEvent(event);
  });
  // Settings navigation via SPA link keeps the originally captured event.
  await page.getByRole("link", { name: "Settings", exact: true }).click();
  const install = page.getByRole("button", { name: "Install Achernar" });
  await expect(install).toHaveCount(0);
  await expect(page.getByText("Switch out of Night to open the browser’s install prompt.")).toBeVisible();
  expect(await page.evaluate(() => sessionStorage.getItem("test-install-prompt"))).toBeNull();
  await page.getByRole("radio", { name: "Graphite" }).click();
  await install.click();
  await expect(install).toHaveCount(0);
  expect(await page.evaluate(() => sessionStorage.getItem("test-install-prompt"))).toBe("invoked");
  await expect(page.getByText(/Add to Home Screen in your browser menu/)).toBeVisible();
});

test("insecure pages show installation and clipboard fallbacks", async ({ page, browserName, baseURL }) => {
  await page.addInitScript(() => Object.defineProperty(window, "isSecureContext", { value: false }));
  await installScenario(page, r50Scenario(), browserName === "webkit" ? baseURL : undefined);
  await page.goto("/settings");
  await expect(page.getByText("Open this rig over HTTPS to install Achernar on this device.")).toBeVisible();
  await expect(page.getByRole("button", { name: "Install Achernar" })).toHaveCount(0);
  await page.goto("/equipment/camera");
  const input = page.getByRole("textbox", { name: "Connection ID" });
  await expect(input).toBeVisible();
  await input.focus();
  const selected = await input.evaluate((field: HTMLInputElement) => field.value.slice(field.selectionStart!, field.selectionEnd!));
  expect(selected.length).toBeGreaterThan(0);
  await expect(input).toHaveValue(selected);
  await expect(page.getByText("Copy unavailable here: select the text")).toBeVisible();
});

test.describe("touch wake lock", () => {
  test.use({ hasTouch: true, viewport: { width: 768, height: 900 } });

  test("holds while streaming and releases on leaving Observe", async ({ page, browserName, baseURL }) => {
    await page.addInitScript(() => {
      localStorage.setItem("achernar.prefs.v1", JSON.stringify({ keepScreenAwake: true }));
      Object.defineProperty(navigator, "wakeLock", {
        value: {
          request: async () => Object.assign(new EventTarget(), {
            released: false,
            release: async () => sessionStorage.setItem("test-wake-lock", "released"),
          }),
        },
      });
    });
    await installScenario(page, r50Scenario(), browserName === "webkit" ? baseURL : undefined);
    await page.goto("/observe");
    await expect(page.getByText("Screen kept awake")).toBeVisible();
    await page.getByRole("link", { name: "Settings", exact: true }).click();
    await expect.poll(() => page.evaluate(() => sessionStorage.getItem("test-wake-lock"))).toBe("released");
  });

  test("insecure fallback appears while live view is active", async ({ page, browserName, baseURL }) => {
    await page.addInitScript(() => {
      localStorage.setItem("achernar.prefs.v1", JSON.stringify({ keepScreenAwake: true }));
      Object.defineProperty(window, "isSecureContext", { value: false });
    });
    await installScenario(page, r50Scenario(), browserName === "webkit" ? baseURL : undefined);
    await page.goto("/observe");
    await expect(page.getByText("Keep-awake needs HTTPS. Set the device’s auto-lock instead.")).toBeVisible();
  });
});
