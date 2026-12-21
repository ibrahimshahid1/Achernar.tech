import AxeBuilder from "@axe-core/playwright";
import { expect } from "@playwright/test";
import { test } from "./fixtures/scenarioTheme";
import { channelMax } from "./fixtures/png";
import { daemonObservation } from "../src/lib/telemetry/visionObservation.fixtures";
import { cocFixture } from "./fixtures/coc";
import { TELEMETRY_WS, installScenario } from "./fixtures/scenarios";

async function expectAccessible(page: import("@playwright/test").Page) {
  const result = await new AxeBuilder({ page })
    .include('[data-slot="intelligence"]')
    .withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa"])
    .analyze();
  expect(result.violations.map((rule) => [rule.id, rule.nodes.map((node) => node.target)])).toEqual([]);
}

test("S7 and S14 · evidence limits the annunciator and the model table", async ({ page }) => {
  const { scenario, camera } = cocFixture(true);
  camera.latest_frame.format = "Mono16";
  await installScenario(page, scenario);
  await page.route("http://127.0.0.1:9/api/v1/focus/status", async (route) => {
    await new Promise((resolve) => setTimeout(resolve, 2_300));
    await route.abort().catch(() => {});
  });
  await page.routeWebSocket(TELEMETRY_WS, (socket) => {
    const send = () =>
      socket.send(
        JSON.stringify({
          type: "VISION_UPDATE",
          observation: daemonObservation("Valid", {
            timestamp: new Date().toISOString(),
            fqe_hfr_px: 2.5,
            fqe_model_version: "demo-1",
          }),
        }),
      );
    send();
    const timer = setInterval(send, 800);
    socket.onClose(() => clearInterval(timer));
  });
  await page.goto("/intelligence");
  const annunciator = page.getByRole("table", { name: "Automation by subsystem" });
  const focus = annunciator
    .getByRole("row")
    .filter({ has: page.getByRole("rowheader", { name: "Focus", exact: true }) });
  await expect(focus).toContainText("A sweep may be running (focus status is blocked during sweeps)");
  await expect(focus).toContainText("none active");
  await expect(focus).toContainText("Shadow evaluation");
  await expect(focus).not.toContainText("CLASSICAL AF");
  await expect(page.getByRole("row", { name: /COC · Teacher assisted/ })).toContainText("Not eligible");
  await expect(page.getByRole("row", { name: /COC · Human only/ })).toContainText("Missing bundle");
  const fqe = page.getByRole("row", { name: /FQE.+demo-1/ });
  await expect(fqe.getByRole("cell")).toHaveText(["FQE", "—", "demo-1", "—", "—"]);
  await expect(page.getByText(/documented in v6 §1.1/)).toBeVisible();
  await expect(page.getByRole("region", { name: "Compute profile" })).toContainText("Planned");
  await expect(page.getByText("No recorded drift evaluations")).toBeVisible();
  await expectAccessible(page);
});

test("S7 · cloud review retains view, region, prediction, freeze and save behavior", async ({ page }) => {
  const { scenario, sample, status } = cocFixture();
  const control = await installScenario(page, scenario);
  await page.clock.setFixedTime(new Date(sample.source_timestamp * 1000));
  await page.goto("/intelligence/cloud");
  const panel = page.getByRole("region", { name: "Cloud model local validation" });
  await expect(panel).toContainText("Shadow only");
  const view = panel.getByRole("combobox", { name: "View", exact: true });
  if (await view.evaluate((field) => field instanceof HTMLSelectElement)) {
    await view.selectOption("wide_field");
  } else {
    await view.click();
    await page.getByRole("option", { name: "Wide-field lens sky", exact: true }).click();
  }
  await expect(panel.getByRole("button", { name: "Freeze a review frame" })).toBeDisabled();
  await panel.getByRole("button", { name: "Apply camera view" }).click();
  await expect.poll(() => control.sent.filter((x) => x.action === "coc.configure").length).toBe(1);
  expect(control.sent.find((x) => x.action === "coc.configure")?.payload).toMatchObject({
    enabled: true,
    capture_context: { view: "wide_field", optics: { kind: "lens" } },
    context: sample.context,
  });
  await panel.getByRole("button", { name: "Select sky region" }).click();
  await panel.locator('[data-slot="coc-input"]').scrollIntoViewIfNeeded();
  const input = await panel.locator('[data-slot="coc-input"]').boundingBox();
  if (!input) throw Error("missing COC input");
  await page.mouse.move(input.x + input.width * 0.2, input.y + input.height * 0.25);
  await page.mouse.down();
  await page.mouse.move(input.x + input.width * 0.75, input.y + input.height * 0.8);
  await page.mouse.up();
  await panel.getByRole("button", { name: "Apply selected region" }).click();
  await expect.poll(() => control.sent.filter((x) => x.action === "coc.configure").length).toBe(2);
  expect(control.sent.filter((x) => x.action === "coc.configure").at(-1)?.payload).toMatchObject({
    context: sample.context,
    roi: { left: expect.any(Number), top: expect.any(Number), right: expect.any(Number), bottom: expect.any(Number) },
  });
  status.roi = { left: 0.2, top: 0.25, right: 0.75, bottom: 0.8 };
  status.roi_valid_for_current_camera = true;
  await panel.getByRole("button", { name: "Refresh model status" }).click();
  await panel.getByRole("button", { name: "Clear region" }).click();
  await expect.poll(() => control.sent.filter((x) => x.action === "coc.configure").length).toBe(3);
  expect(control.sent.filter((x) => x.action === "coc.configure").at(-1)?.payload).toMatchObject({ roi: null });
  await panel.getByRole("button", { name: "Show prediction" }).click();
  await expect(panel.getByText("Cloud cover: Unavailable", { exact: true })).toBeVisible();
  await panel.getByRole("button", { name: "Freeze a review frame" }).click();
  await expect(panel).toContainText("save within two minutes");
  await expect(panel.getByRole("button", { name: "Select sky region" })).toBeDisabled();
  await panel.getByRole("textbox", { name: "Review notes" }).fill("Fixture clouds above the local horizon.");
  await panel.getByRole("button", { name: "Save frozen review sample" }).click();
  await expect(panel.getByText("Saved review sample: /reviews/review-frame")).toBeVisible();
  expect(control.sent.find((x) => x.action === "coc.save_sample")?.payload).toEqual({
    sample_id: sample.sample_id,
    notes: "Fixture clouds above the local horizon.",
  });
  await panel.getByRole("button", { name: "Freeze a review frame" }).click();
  await panel.getByRole("button", { name: "Return to live" }).click();
  await expect(panel.getByRole("button", { name: "Return to live" })).toHaveCount(0);
  await expectAccessible(page);
});

test("S8 · Intelligence and the protected overlay work on a phone in Night", async ({ page }) => {
  const { scenario, sample } = cocFixture();
  await installScenario(page, scenario);
  await page.setViewportSize({ width: 360, height: 780 });
  await page.clock.setFixedTime(new Date(sample.source_timestamp * 1000));
  await page.addInitScript(() => {
    localStorage.setItem("achernar.prefs.v1", JSON.stringify({ theme: "night", nightLevel: 1, nightCalibrated: true }));
  });
  await page.goto("/intelligence");
  await expect(page.getByRole("table", { name: "Automation by subsystem" })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(360);
  expect(channelMax(await page.screenshot())).toMatchObject({ g: 0, b: 0 });
  await page.getByRole("link", { name: "Cloud validation", exact: true }).click();
  const panel = page.getByRole("region", { name: "Cloud model local validation" });
  await panel.getByRole("button", { name: "Show prediction" }).click();
  await expect(panel.getByText("Class colours are not distinguishable in Night.", { exact: false })).toBeVisible();
  await panel.getByRole("combobox", { name: "View", exact: true }).click();
  await expect(page.getByRole("option", { name: "Wide-field lens sky" })).toBeVisible();
  await page.keyboard.press("Escape");
  expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(360);
  expect(channelMax(await page.screenshot())).toMatchObject({ g: 0, b: 0 });
});
