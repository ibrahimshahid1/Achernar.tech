import { expect } from "@playwright/test";
import { test } from "./fixtures/scenarioTheme";
import { daemonObservation } from "../src/lib/telemetry/visionObservation.fixtures";
import { installScenario, r50Scenario, streamFrames, TELEMETRY_WS } from "./fixtures/scenarios";

const HTTP = "http://127.0.0.1:9/api/v1/focus/";
const idle = { run_id: "", state: "Idle", best_position: null, best_hfr: null, samples_count: 0 };

function simulatorFocus() {
  const scenario = r50Scenario({ focuser: true, driverId: "sim" });
  if (scenario.status === "fail") throw Error("expected a live scenario");
  scenario.derived.push("Connected focuser driver is sim. Focus status, start, abort and drift responses derived.");
  scenario.status = {
    ...scenario.status,
    focuser: { ...(scenario.status.focuser as object), driver: "sim" },
  };
  scenario.replies["GET focus/status"] = { status: 200, body: idle };
  scenario.replies["GET focus/history"] = { status: 200, body: [] };
  scenario.replies["GET focus/drift"] = { status: 200, body: { status: "uninitialized" } };
  scenario.replies["POST focus/abort"] = { status: 200, body: {} };
  return scenario;
}

test("S14 · a blocked sweep probe leaves Start disabled and Abort available", async ({ page }) => {
  const control = await installScenario(page, simulatorFocus());
  await page.route(HTTP + "status", () => new Promise((resolve) => setTimeout(resolve, 2500)));
  await page.goto("/observe/focus");
  const card = page.locator('[data-slot="focus-run-card"]');
  await expect(card).toContainText("A sweep may be running (focus status is blocked during sweeps)");
  await expect(card.getByRole("button", { name: "Start autofocus" })).toBeDisabled();
  await card.getByRole("button", { name: "Abort autofocus" }).click();
  await expect.poll(() => control.sent.some((x) => x.action === "POST focus/abort")).toBe(true);
  expect(control.sent.some((x) => x.action === "POST focus/run")).toBe(false);
  expect(control.sent.some((x) => x.action === "GET focus/history")).toBe(false);
});

test("Sweep preflight gives range, supports pending abort, and displays the finished result", async ({ page }) => {
  const control = await installScenario(page, simulatorFocus());
  let finishRun!: () => void;
  const wait = new Promise<void>((resolve) => {
    finishRun = resolve;
  });
  const payloads: unknown[] = [];
  await page.route(HTTP + "run", async (route) => {
    payloads.push(route.request().postDataJSON());
    await wait;
    await route.fulfill({
      json: { run_id: "sim-run", state: "Aborted", best_position: null, best_hfr: null, samples_count: 2 },
    });
  });
  await page.goto("/observe/focus");
  const card = page.locator('[data-slot="focus-run-card"]');
  await card.getByRole("button", { name: "Start autofocus" }).click();
  await expect(card).toContainText(/±3 points × 50 steps around 12\s450/);
  const before = control.sent.filter((x) => x.action === "GET focus/status").length;
  await card.getByRole("button", { name: "Begin sweep" }).click();
  try {
    await expect(card.getByText("Running", { exact: true })).toBeVisible();
    await expect(card.getByRole("button", { name: "Start autofocus" })).toBeDisabled();
    await card.getByRole("button", { name: "Abort autofocus" }).click();
    await expect.poll(() => control.sent.some((x) => x.action === "POST focus/abort")).toBe(true);
    expect(control.sent.filter((x) => x.action === "GET focus/status")).toHaveLength(before);
    expect(payloads).toEqual([
      { method: "classical", sweep_radius_points: 3, step_size: 50, sweep_pattern: "monotonic" },
    ]);
  } finally {
    finishRun();
  }
  await expect(card.locator("[data-slot=focus-run-result]")).toContainText("Aborted");
  await expect(card.locator("[data-slot=focus-run-result]")).toContainText("2 samples");
});

test("Measured focus reports best HFR and the J/K hotkeys stay inside the focuser pane", async ({ page }) => {
  const scenario = simulatorFocus();
  if (scenario.status === "fail") throw Error("expected a live scenario");
  scenario.status.camera = {
    ...(scenario.status.camera as object),
    latest_frame: { format: "Mono16", width: 960, height: 640 },
  };
  const descriptor = scenario.replies["camera.descriptor"];
  if (descriptor && descriptor !== "fail") {
    const recorded = descriptor.body as { formats: { format: string }[] };
    recorded.formats[0].format = "Mono16";
  }
  const control = await installScenario(page, scenario);
  await streamFrames(page);
  let hfr = 2.1;
  await page.routeWebSocket(TELEMETRY_WS, (ws) => {
    const send = () =>
      ws.send(
        JSON.stringify({
          type: "VISION_UPDATE",
          observation: daemonObservation("Valid", { timestamp: new Date().toISOString(), hfr_px: hfr }),
        }),
      );
    send();
    const timer = setInterval(send, 500);
    ws.onClose(() => clearInterval(timer));
  });
  await page.goto("/observe/focus");
  const focus = page.locator("[data-slot=focus-tab]");
  await expect(focus).toContainText("Best this session · 2.10 px");
  hfr = 3.2;
  await expect(focus).toContainText("3.20 px HFR");
  await focus.getByRole("button", { name: "Reset best" }).click();
  await expect(focus).toContainText("Best this session · 3.20 px");
  const input = focus.getByRole("spinbutton", { name: "Absolute position (steps)" });
  await input.press("j");
  expect(control.sent.some((x) => x.action === "focuser.move_relative")).toBe(false);
  await page.locator("[data-slot=image-viewport]").press("Shift+K");
  expect(control.sent.some((x) => x.action === "focuser.move_relative")).toBe(false);
  await focus.getByRole("region", { name: "Focuser controls" }).press("Shift+K");
  await expect
    .poll(() => control.sent.find((x) => x.action === "focuser.move_relative")?.payload)
    .toEqual({ steps: 100 });
});
