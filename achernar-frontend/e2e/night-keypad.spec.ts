import { expect, test } from "@playwright/test";
import { cocFixture } from "./fixtures/coc";
import { channelMax } from "./fixtures/png";
import { installScenario, r50Scenario } from "./fixtures/scenarios";

test.describe("Night on a coarse pointer", () => {
  test.use({ viewport: { width: 360, height: 780 }, hasTouch: true });

  test.beforeEach(async ({ page }) => {
    await page.addInitScript(() => {
      localStorage.setItem("achernar.prefs.v1", JSON.stringify({ theme: "night", nightLevel: 0.4, nightCalibrated: true }));
    });
  });

  test("the Night dimmer has a named 44 px touch target", async ({ page }) => {
    await installScenario(page, r50Scenario());
    await page.goto("/settings");
    const dimmer = page.getByRole("slider", { name: "Night dimmer" });
    await expect(dimmer).toBeVisible();
    const target = page.locator('[data-slot="slider"]').filter({ has: dimmer });
    expect((await target.boundingBox())?.height).toBeGreaterThanOrEqual(44);
  });

  test("applies Capture exposure by touch or keyboard and cancels without sending a capture", async ({ page }) => {
    const control = await installScenario(page, r50Scenario({ focuser: true }));
    await page.goto("/observe?panel=capture");
    const exposure = page.getByRole("spinbutton", { name: "Exposure", exact: true });
    const keypad = page.getByRole("dialog", { name: "Exposure" });
    await expect(exposure).toHaveAttribute("inputmode", "none");
    const before = await exposure.inputValue();
    await exposure.tap();
    await expect(keypad).toBeVisible();
    const digit = keypad.getByRole("button", { name: "2", exact: true });
    const bounds = await digit.boundingBox();
    expect(bounds?.height).toBeGreaterThanOrEqual(44);
    expect(bounds?.width).toBeGreaterThanOrEqual(44);
    await page.getByRole("button", { name: /^Stop motion/ }).tap({ trial: true });
    expect(channelMax(await page.screenshot())).toMatchObject({ g: 0, b: 0 });
    await digit.tap();
    await keypad.getByRole("button", { name: "Cancel" }).tap();
    await expect(exposure).toHaveValue(before);
    await expect(exposure).toBeFocused();
    await exposure.press("Enter");
    await expect(keypad.getByRole("status")).toBeFocused();
    await page.keyboard.type("2.75");
    await page.keyboard.press("Enter");
    await expect(keypad).toBeHidden();
    await expect(exposure).toHaveValue("2.750");
    await exposure.tap();
    await digit.tap();
    await page.keyboard.press("Escape");
    await expect(exposure).toHaveValue("2.750");
    await expect(keypad).toBeHidden();
    expect(control.sent.some((entry) => entry.action === "camera.capture")).toBe(false);
  });

  test("Cloud uses a Radix list and can edit optional optics without a native number field", async ({ page }) => {
    const { scenario, sample } = cocFixture();
    const control = await installScenario(page, scenario);
    await page.clock.setFixedTime(new Date(sample.source_timestamp * 1000));
    await page.goto("/intelligence/cloud");
    const view = page.getByRole("combobox", { name: "View" });
    await expect(view).toHaveJSProperty("tagName", "BUTTON");
    await view.tap();
    await page.getByRole("option", { name: "Wide-field lens sky" }).tap();
    const focalLength = page.getByRole("spinbutton", { name: "Focal length (mm)" });
    await expect(focalLength).toHaveAttribute("type", "text");
    await expect(focalLength).toHaveAttribute("inputmode", "none");
    await expect(page.getByRole("textbox", { name: "Camera body" })).toHaveAttribute("autocomplete", "off");
    await expect(page.locator("select,input[type=number]")).toHaveCount(0);
    await focalLength.tap();
    const keypad = page.getByRole("dialog", { name: "Focal length (mm)" });
    await keypad.getByRole("button", { name: "2", exact: true }).tap();
    await keypad.getByRole("button", { name: "4", exact: true }).tap();
    await keypad.getByRole("button", { name: "Apply", exact: true }).tap();
    await expect(focalLength).toHaveValue("24");
    expect(control.sent.some((entry) => entry.action === "coc.configure")).toBe(false);
    await page.getByRole("button", { name: "Apply camera view" }).tap();
    await expect.poll(() => control.sent.find((entry) => entry.action === "coc.configure")?.payload).toMatchObject({
      capture_context: { optics: { focal_length_mm: 24 } },
    });
  });

  test("Escape closes the keypad and restores focus inside the tablet inspector", async ({ page }) => {
    await page.setViewportSize({ width: 780, height: 760 });
    await installScenario(page, r50Scenario());
    await page.goto("/observe?panel=capture");
    await page.getByRole("button", { name: "Inspector", exact: true }).tap();
    const inspector = page.getByRole("dialog", { name: "Inspector" });
    const exposure = inspector.getByRole("spinbutton", { name: "Exposure" });
    await exposure.tap();
    const keypad = page.getByRole("dialog", { name: "Exposure" });
    await keypad.getByRole("button", { name: "4", exact: true }).tap();
    await page.keyboard.press("Escape");
    await expect(keypad).toBeHidden();
    await expect(inspector).toBeVisible();
    await expect(exposure).toBeFocused();
  });
});

for (const theme of ["graphite", "daylight"] as const) {
  test(`Cloud keeps its desktop number and select controls in ${theme}`, async ({ page }) => {
    const { scenario, sample } = cocFixture();
    await installScenario(page, scenario);
    await page.clock.setFixedTime(new Date(sample.source_timestamp * 1000));
    await page.addInitScript((theme) => localStorage.setItem("achernar.prefs.v1", JSON.stringify({ theme })), theme);
    await page.goto("/intelligence/cloud");
    const view = page.getByRole("combobox", { name: "View" });
    await expect(view).toHaveJSProperty("tagName", "SELECT");
    await view.selectOption("wide_field");
    const focalLength = page.getByRole("spinbutton", { name: "Focal length (mm)" });
    await expect(focalLength).toHaveAttribute("type", "number");
    await focalLength.fill("24.5");
    await expect(focalLength).toHaveValue("24.5");
    await expect(page.getByRole("dialog", { name: "Focal length (mm)" })).toHaveCount(0);
  });
}
