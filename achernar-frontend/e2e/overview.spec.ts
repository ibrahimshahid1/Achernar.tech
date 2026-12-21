import AxeBuilder from "@axe-core/playwright";
import { expect, type Page } from "@playwright/test";
import { test } from "./fixtures/scenarioTheme";
import {
  ANALYSIS_REASON,
  analysisUnavailableFeed,
  installScenario,
  r50Scenario,
  streamFrames,
  TELEMETRY_WS,
  type Scenario,
} from "./fixtures/scenarios";
import { daemonObservation, withPlaceholderZeros } from "../src/lib/telemetry/visionObservation.fixtures";
import { channelMax } from "./fixtures/png";

const overview = (page: Page) => page.locator('[data-slot="overview"]');
const region = (page: Page, name: string) => overview(page).locator(`[data-region="${name}"]`);
const TAGS = ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"];

test("S1 · Overview reads R50 provenance, a low-rate thumbnail and its single rig row", async ({ page }) => {
  const scenario = r50Scenario();
  const control = await installScenario(page, scenario);
  await streamFrames(page);
  await analysisUnavailableFeed(page);
  await page.goto("/overview");
  await expect(region(page, "rig").locator("[data-device]")).toHaveCount(1);
  await expect(region(page, "rig")).toContainText("Canon EOS R50");
  await expect(region(page, "rig").locator('[data-slot="overview-missing"]')).toHaveCount(1);
  await expect(region(page, "measurements")).toContainText(ANALYSIS_REASON);
  const thumbnail = page.getByRole("img", { name: "Live camera thumbnail" });
  await expect
    .poll(() =>
      thumbnail.evaluate((canvas: HTMLCanvasElement) => {
        return canvas
          .getContext("2d")
          ?.getImageData(0, 0, canvas.width, canvas.height)
          .data.some((v) => v > 0);
      }),
    )
    .toBe(true);
  await expect(region(page, "automation")).toContainText("MANUAL");
  await expect(region(page, "automation")).toContainText("Advisory · none active");
  await expect(overview(page)).not.toContainText(/(?:^| )0 ADU|0 \/ 0/);
  control.set(r50Scenario({ streaming: false }));
  await expect(thumbnail).toHaveCount(0);
  await expect(region(page, "session")).toContainText("Camera idle");
});

test("S2 · Overview reports a failed link without suggesting missing equipment", async ({ page }) => {
  await installScenario(page, { ...r50Scenario(), status: "fail" });
  await page.goto("/overview");
  await expect(region(page, "link")).toContainText("No daemon link");
  await expect(region(page, "rig")).toContainText("Hardware state unknown.");
  await expect(region(page, "rig")).not.toContainText("Not configured");
  await expect(region(page, "session").getByRole("img")).toHaveCount(0);
});

test("S5 · Overview ignores numeric placeholders in an unmeasured frame", async ({ page }) => {
  await installScenario(page, r50Scenario());
  await page.routeWebSocket(TELEMETRY_WS, (ws) => {
    const send = () =>
      ws.send(
        JSON.stringify({
          type: "VISION_UPDATE",
          observation: withPlaceholderZeros(daemonObservation("EmptyFrame", { timestamp: new Date().toISOString() })),
        }),
      );
    send();
    const interval = setInterval(send, 1000);
    ws.onClose(() => clearInterval(interval));
  });
  await page.goto("/overview");
  await expect(region(page, "measurements")).toContainText("Analysis unavailable · preview format");
  await expect(region(page, "measurements")).not.toContainText(/0 ADU|0 \/ 0/);
});

test("S11 · Overview acknowledges a fresh alert and orders it above Session on a phone", async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 780 });
  const scenario = r50Scenario({ focuser: true });
  const status = scenario.status as Record<string, unknown>;
  (status.focuser as Record<string, unknown>).moving = true;
  scenario.derived.push("Focuser reported moving before simulated link loss");
  const control = await installScenario(page, scenario);
  await page.goto("/overview");
  const rig = region(page, "rig");
  await expect(rig).toContainText("Moving");
  const lost = structuredClone(scenario) as Scenario;
  const lostStatus = lost.status as Record<string, unknown>;
  lostStatus.focuser = null;
  (lostStatus.device_health as Record<string, unknown>).focuser = {
    connected: false,
    connection_id: "foc-fixture",
    status: "disconnected",
    last_error: "timed out",
  };
  lost.derived.push("Focuser lost after motion with daemon timeout evidence");
  control.set(lost);
  const alerts = region(page, "alerts");
  await expect(alerts).toContainText("Focuser lost while moving");
  await expect(rig.locator("[data-device=focuser]")).toContainText("Lost");
  await alerts.getByRole("button", { name: "Acknowledge" }).click();
  await expect(alerts).toContainText("Acknowledged");
  await expect(region(page, "activity")).toContainText("Focuser lost while moving");
  const top = await alerts.boundingBox();
  const session = await region(page, "session").boundingBox();
  expect(top!.y).toBeLessThan(session!.y);
  expect(await overview(page).evaluate((el) => el.scrollWidth)).toBeLessThanOrEqual(360);
});

test("S14 · Overview shows unknown focus authority after a blocked sweep probe", async ({ page }) => {
  await installScenario(page, r50Scenario({ driverId: "sim", focuser: true }));
  await page.route("http://127.0.0.1:9/api/v1/focus/status", async (route) => {
    await new Promise((resolve) => setTimeout(resolve, 2200));
    await route.fulfill({ json: { state: "Idle" } }).catch(() => undefined);
  });
  await page.goto("/overview");
  await expect(region(page, "automation")).toContainText("A sweep may be running");
  await expect(region(page, "automation")).not.toContainText("MANUAL");
});

for (const theme of ["graphite", "daylight", "night"] as const) {
  test(`Overview ${theme} contrast, accessible names and navigation`, async ({ page }) => {
    await page.addInitScript(
      (theme) =>
        localStorage.setItem(
          "achernar.prefs.v1",
          JSON.stringify({
            theme,
            nightCalibrated: true,
            nightLevel: 1,
          }),
        ),
      theme,
    );
    await installScenario(page, r50Scenario());
    await streamFrames(page);
    await analysisUnavailableFeed(page);
    await page.goto("/overview");
    await expect(region(page, "measurements")).toContainText(ANALYSIS_REASON);
    const axe = new AxeBuilder({ page }).withTags(TAGS);
    if (theme === "night") axe.disableRules(["color-contrast"]);
    expect((await axe.analyze()).violations.map(({ id, nodes }) => [id, nodes.map((node) => node.target)])).toEqual([]);
    if (theme === "night") expect(channelMax(await page.screenshot())).toMatchObject({ g: 0, b: 0 });
    await region(page, "measurements").getByRole("link", { name: "Open Quality" }).click();
    await expect(page).toHaveURL(/\/observe\?panel=quality$/);
  });
}

test("S4/S10 · simulated exposure and latest session capture have separate readouts", async ({ page }) => {
  const scenario = r50Scenario({ driverId: "sim", activity: "exposing", progress: 0.3, exposureS: 300 });
  await installScenario(page, scenario);
  await page.addInitScript(() => {
    const result = {
      id: "simulated-frame",
      status: "committed",
      width: 800,
      height: 600,
      assets: [{}, {}],
      metadata: { exposure: 4, iso: 800, warnings: ["One sensor warning."] },
    };
    sessionStorage.setItem("achernar.captures.v1", JSON.stringify([{ id: result.id, at: Date.now(), result }]));
  });
  await page.goto("/overview");
  const session = region(page, "session");
  await expect(session).toContainText("Exposing");
  await expect(session).toContainText("800×600");
  await expect(session).toContainText("ISO 800");
  await expect(session).toContainText("2 assets");
  await expect(session.getByRole("link", { name: "View capture" })).toHaveAttribute("href", "/observe?panel=capture");
  await expect(region(page, "rig").locator("[data-device=camera]")).toContainText("Simulator");
});

test("S7 · live raw measurements keep research models in shadow", async ({ page }) => {
  const scenario = r50Scenario({ driverId: "sim" });
  const status = scenario.status as Record<string, unknown>;
  const camera = status.camera as Record<string, unknown>;
  camera.latest_frame = { format: "Mono16", width: 800, height: 600 };
  scenario.derived.push("Simulated Mono16 camera frame with Valid measurement and research shadow COC + FQE");
  scenario.replies["coc.status"] = {
    status: 200,
    body: {
      contract_version: "coc-segmentation-v1",
      shadow_only: true,
      runtime_eligible: false,
      enabled: true,
      local_camera_qualified: false,
      models: [],
      capture_context: {
        camera_body: null,
        view: "unknown",
        optics: { kind: "unknown", lens_model: null, focal_length_mm: null, telescope: null, barlow: null },
      },
    },
  };
  await installScenario(page, scenario);
  await streamFrames(page);
  await page.routeWebSocket(TELEMETRY_WS, (ws) => {
    const send = () =>
      ws.send(
        JSON.stringify({
          type: "VISION_UPDATE",
          observation: daemonObservation("Valid", {
            timestamp: new Date().toISOString(),
            hfr_px: 2.4,
            fqe_hfr_px: 2.5,
          }),
        }),
      );
    send();
    const interval = setInterval(send, 1000);
    ws.onClose(() => clearInterval(interval));
  });
  await page.goto("/overview");
  await expect(region(page, "session")).toContainText("Mono16 → asinh JPEG 8-bit");
  await expect(region(page, "measurements")).toContainText("2.40 px");
  const automation = region(page, "automation");
  await expect(automation).toContainText("Cloud · SHADOW · Research");
  await expect(automation).toContainText("FQE · SHADOW");
});

test("S6 · a stale relay removes the live thumbnail and readings from Overview", async ({ page }) => {
  const scenario = r50Scenario({ focuser: true });
  const ctl = await installScenario(page, scenario);
  await streamFrames(page);
  await analysisUnavailableFeed(page);
  await page.goto("/overview");
  const thumbnail = region(page, "session").getByRole("img", { name: "Live camera thumbnail" });
  await expect(thumbnail).toBeVisible();
  await expect(region(page, "rig")).toContainText("Canon EOS R50");
  ctl.set({ ...scenario, statusDelayMs: 8000 });
  await expect(region(page, "link")).toContainText(/stale/i, { timeout: 12000 });
  await expect(thumbnail).toHaveCount(0);
  await expect(region(page, "rig")).toContainText("Hardware state unknown");
  await expect(region(page, "measurements")).not.toContainText(ANALYSIS_REASON);
});
