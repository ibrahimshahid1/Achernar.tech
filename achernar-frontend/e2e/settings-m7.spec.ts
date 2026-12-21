import { expect, test } from "@playwright/test";
import { idleScenario, installScenario } from "./fixtures/scenarios";

test("Selecting a relay rig reloads the tab and pins status requests", async ({ page }) => {
  const otherRig = "00000000-0000-0000-0000-000000000071";
  const targets: (string | undefined)[] = [];
  page.on("request", (request) => {
    if (!request.url().endsWith("/equipment/command/") || request.method() !== "POST") return;
    const body = request.postDataJSON();
    if (body.action === "equipment.status") targets.push(body.daemon_id);
  });
  await installScenario(page, idleScenario());
  await page.route("**/equipment/daemons/", (route) => route.fulfill({
    json: [{ id: otherRig, hardware_id: "second-omni", site_name: "Test rig", is_connected: true }],
    headers: { "access-control-allow-origin": "*" },
  }));
  await page.goto("/settings");
  await expect.poll(() => targets.includes(undefined)).toBe(true);
  await page.getByRole("button", { name: "Test rig · second-omni" }).click();
  await expect.poll(() => targets.includes(otherRig)).toBe(true);
  await expect(page.getByRole("button", { name: "Test rig · second-omni" })).toHaveAttribute("aria-pressed", "true");
  await page.getByRole("button", { name: "Automatic rig" }).click();
  await expect.poll(() => targets.at(-1)).toBeUndefined();
  await expect(page.getByRole("button", { name: "Automatic rig" })).toHaveAttribute("aria-pressed", "true");
});

test("Settings apply local-only time and restore saved pane layouts", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await installScenario(page, idleScenario());
  await page.goto("/settings");
  const status = page.getByRole("contentinfo", { name: "Status" });
  await expect(status.getByText("UTC", { exact: true })).toBeVisible();
  await page.getByRole("combobox", { name: "Time" }).click();
  await page.getByRole("option", { name: "Local only" }).click();
  await expect(status.getByText("UTC", { exact: true })).toHaveCount(0);
  await expect(status.getByText("Local", { exact: true })).toBeVisible();
  await page.evaluate(() => localStorage.setItem("achernar.layout.v1", JSON.stringify({ observe: { large: { sizePx: 390, collapsed: true } } })));
  await page.getByRole("button", { name: "Reset pane layouts" }).click();
  await expect(page.getByText("Pane layouts reset.")).toBeVisible();
  expect(await page.evaluate(() => localStorage.getItem("achernar.layout.v1"))).toBeNull();
});
