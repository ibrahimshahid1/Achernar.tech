import { readFile } from "node:fs/promises";
import AxeBuilder from "@axe-core/playwright";
import { expect } from "@playwright/test";
import { test } from "./fixtures/scenarioTheme";
import { installScenario, r50Scenario, streamFrames } from "./fixtures/scenarios";

test("S12 · Diagnostics reports measured clock skew and retained preview provenance", async ({ page }) => {
  await installScenario(page, r50Scenario());
  await streamFrames(page, { offsetMs: 4200 });
  await page.goto("/observe");
  await expect(page.locator('[data-slot="image-viewport"]')).toContainText(/clock/i);
  await page.getByRole("link", { name: "Diagnostics", exact: true }).first().click();
  const clock = page.getByRole("region", { name: "Clock", exact: true });
  await expect(clock).toContainText(/4\.\d+ s · rig timestamps ahead of this device/);
  await expect(page.getByRole("region", { name: "Preview pipeline" })).toContainText("Camera WebSocket");
  const link = page.getByRole("region", { name: "Link", exact: true });
  await expect(link).toContainText("Same-machine browser");
  await expect(link).toContainText(/Status latency p95\s*\d/);
  expect(await page.getByRole("button", { name: "Restart daemon" }).count()).toBe(0);
});

test("Diagnostics displays device probes and exports structured browser activity", async ({ page }) => {
  const scenario = r50Scenario();
  scenario.replies["equipment.discover"] = {
    status: 200,
    body: {
      cameras: [],
      mounts: [],
      probes: [],
      device_probes: [
        { equipment_type: "mount", driver_id: "alpaca", status: "timeout", detail: "test-private-message" },
      ],
      scanned_at: "2026-12-20T21:00:00Z",
      notes: ["Alpaca probe finished"],
    },
  };
  await installScenario(page, scenario);
  await page.goto("/equipment/mount");
  await page.getByRole("button", { name: "Add Mount", exact: true }).click();
  await page.getByLabel("Alpaca server URL").fill("http://127.0.0.1:32323");
  await page.getByRole("button", { name: "Query Alpaca server", exact: true }).click();
  await expect(page.getByText("test-private-message", { exact: false }).first()).toHaveCount(1);
  await page.keyboard.press("Escape");
  await page.getByRole("link", { name: "Diagnostics", exact: true }).first().click();
  const discovery = page.getByRole("region", { name: "Discovery", exact: true });
  await discovery.locator("summary").first().click();
  await expect(discovery).toContainText("timeout");
  await expect(discovery).toContainText("test-private-message");
  await page.getByRole("link", { name: "Full activity and equipment journal" }).click();
  await expect(page).toHaveURL(/\/diagnostics\/activity$/);
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Export JSON", exact: true }).click();
  const path = await (await download).path();
  const json = await readFile(path, "utf8");
  expect(JSON.parse(json)).toEqual(
    expect.arrayContaining([expect.objectContaining({ action: "equipment.discover", source: "Command" })]),
  );
  expect(json).not.toMatch(/test-private-message|127\.0\.0\.1|payload|result/);
});

test("Diagnostics remains readable offline on a narrow display", async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 780 });
  await installScenario(page, { ...r50Scenario(), status: "fail" });
  await page.goto("/diagnostics");
  await expect(page.getByRole("region", { name: "Link", exact: true })).toContainText("Not connected");
  await expect(page.getByRole("region", { name: "Environment", exact: true })).toContainText("compact");
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(360);
  const result = await new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21aa"]).analyze();
  expect(result.violations.map((violation) => violation.id)).toEqual([]);
});

test("Pinned relay diagnostics leave direct daemon resources out", async ({ page }) => {
  await page.addInitScript(() => sessionStorage.setItem("achernar.relay-rig", "diagnostics-test-rig"));
  const control = await installScenario(page, r50Scenario());
  await page.goto("/diagnostics");
  await page.getByText("Command registry", { exact: true }).click();
  await expect(page.getByRole("region", { name: "Daemon", exact: true })).toContainText("Unsupported over the relay");
  expect(control.sent.some(({ action }) => action === "commands")).toBe(false);
});

test("Tauri daemon controls require confirmation and report IPC results", async ({ page }) => {
  await page.addInitScript(() => {
    const sent: string[] = [];
    const status = {
      running: true,
      managed: true,
      pid: 91,
      url: "http://127.0.0.1:3030/health",
      detail: "Managed daemon process",
    };
    Object.assign(window, {
      isTauri: true,
      diagnosticsTestCalls: sent,
      __TAURI_INTERNALS__: {
        invoke: async (command: string) => {
          sent.push(command);
          if (command === "stop_daemon")
            Object.assign(status, { running: false, managed: false, pid: null, detail: "Managed daemon stopped" });
          return { ...status };
        },
      },
    });
  });
  await installScenario(page, r50Scenario({ streaming: false }));
  await page.goto("/diagnostics");
  const desktop = page.getByRole("region", { name: "Desktop daemon", exact: true });
  await expect(desktop).toContainText("Managed daemon process");
  await desktop.getByRole("button", { name: "Stop daemon", exact: true }).click();
  const confirm = page.getByRole("alertdialog", { name: "Stop daemon" });
  await expect(confirm).toBeVisible();
  await confirm.getByRole("button", { name: "Cancel", exact: true }).click();
  expect(
    await page.evaluate(() => (window as unknown as { diagnosticsTestCalls: string[] }).diagnosticsTestCalls),
  ).toEqual(["daemon_status"]);
  await desktop.getByRole("button", { name: "Stop daemon", exact: true }).click();
  await confirm.getByRole("button", { name: "Stop daemon", exact: true }).click();
  await expect(desktop).toContainText("Managed daemon stopped");
});
