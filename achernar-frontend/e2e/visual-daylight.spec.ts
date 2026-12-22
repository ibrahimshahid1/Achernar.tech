import { expect, test } from "@playwright/test";
import { daemonObservation } from "../src/lib/telemetry/visionObservation.fixtures";
import { ANALYSIS_REASON, idleScenario, installScenario, r50Scenario } from "./fixtures/scenarios";
import {
  expectDaylightShot,
  visualCoc,
  visualPreview,
  visualRig,
  visualTheme,
  VISUAL_SIZES,
  VISUAL_TIME,
} from "./fixtures/visual-scene";
import { equipmentFixture, mockLabeler, visualObservingSite, visualTonightTarget, workspaceRoutes } from "./fixtures/visual-workspaces";

const desk = VISUAL_SIZES[2];
const viewport = '[data-slot="image-viewport"]';
const ready = "data-state";
const identifier = (name: string) => name.toLowerCase().replaceAll(" ", "-");
const telemetry = (baseURL: string) => `${baseURL.replace(/^http/, "ws")}/ws/telemetry`;

for (const size of VISUAL_SIZES) {
  const dimensions = `${size.width}x${size.height}`;
  test.describe(dimensions, () => {
    test.use({ viewport: size, hasTouch: size.width === 360 });
    for (const route of workspaceRoutes) {
      test(route.name, async ({ page, baseURL }) => {
        await visualTheme(page);
        if (route.path === "/plan") await visualObservingSite(page);
        const preview = route.path.startsWith("/observe") || route.path === "/overview";
        if (route.path === "/label/coc") {
          await mockLabeler(page);
        } else {
          const rig = route.path.startsWith("/intelligence")
            ? visualCoc()
            : preview
              ? r50Scenario({ focuser: true })
              : equipmentFixture();
          await installScenario(page, rig, baseURL);
        }
        if (preview) await visualPreview(page, baseURL!);
        await page.goto(route.path, { waitUntil: "commit" });
        const cameraPhone = route.path === "/observe?panel=camera" && size.width === 360;
        const readyNode = cameraPhone
          ? page.getByRole("tabpanel", { name: "Camera", exact: true })
          : page.locator(route.ready).first();
        await expect(readyNode).toBeVisible();
        if (route.path === "/plan") await visualTonightTarget(page);
        if (route.path === "/overview") {
          await expect(page.locator('[data-region="session"] figcaption')).toContainText("JPEG 8-bit");
        }
        if (route.path.startsWith("/observe")) await expect(page.locator(viewport)).toHaveAttribute(ready, "receiving");
        if (route.path.startsWith("/equipment")) await expect(page.locator("[data-device]")).toHaveCount(7);
        if (route.path === "/intelligence/cloud") {
          await page.getByRole("button", { name: "Show prediction" }).click();
          await expect(page.getByRole("img", { name: "Uncalibrated COC segmentation overlay" })).toBeVisible();
        }
        if (route.path === "/label/coc") {
          expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(size.width);
        }
        await expectDaylightShot(page, `workspaces/${dimensions}/${identifier(route.name)}`);
        if (cameraPhone) {
          await page.getByRole("button", { name: "Camera settings" }).click();
          await expect(page.getByRole("dialog", { name: "Camera settings" })).toBeVisible();
          await expectDaylightShot(page, "scenarios/s09-phone-camera-settings");
        }
      });
    }

    const labThemes = size.width === desk.width ? ["graphite", "night", "daylight"] : ["daylight"];
    for (const theme of labThemes) {
      test(`Lab component sheet · ${theme}`, async ({ page }) => {
        await visualTheme(page, theme);
        await page.goto("/__lab", { waitUntil: "commit" });
        await page.getByRole("combobox", { name: "Columns" }).selectOption(theme);
        await expect(page.locator(`[data-lab-column="${theme}"] [data-lab-section]`).first()).toBeVisible();
        await expect(page).toHaveScreenshot(`lab/${dimensions}/${theme}.png`, {
          fullPage: true,
          maxDiffPixelRatio: 0.001,
        });
      });
    }
  });
}

test.describe("Daylight scenario states", () => {
  test.use({ viewport: desk });
  test.beforeEach(async ({ page }) => visualTheme(page));

  test("S1 R50 only, measured data unavailable", async ({ page, baseURL }) => {
    await visualPreview(page, baseURL!);
    await page.routeWebSocket(telemetry(baseURL!), (socket) =>
      socket.send(
        JSON.stringify({
          type: "VISION_UPDATE",
          observation: daemonObservation("AnalysisUnavailable", {
            timestamp: new Date(VISUAL_TIME).toISOString(),
            analysis_unavailable_reason: ANALYSIS_REASON,
          }),
        }),
      ),
    );
    await visualRig(page, baseURL!, r50Scenario(), "/observe?panel=quality");
    await expect(page.locator(viewport)).toHaveAttribute(ready, "receiving");
    await expect(page.locator('[data-slot="quality-tab"]')).toContainText(ANALYSIS_REASON);
    await expectDaylightShot(page, "scenarios/s01-r50-only");
  });

  test("S2 dark rig link with a functioning workspace", async ({ page, baseURL }) => {
    const idle = idleScenario();
    const offline = { ...idle, status: "fail" } as const;
    const control = await visualRig(page, baseURL!, offline, "/diagnostics");
    await expect(page.getByRole("region", { name: "Link", exact: true })).toContainText("Not connected");
    await expectDaylightShot(page, "scenarios/s02-offline");
    control.set(idle);
    const link = page.getByRole("button", { name: /Daemon link/ });
    await expect(link).toContainText("Link live");
    await page.clock.setFixedTime(VISUAL_TIME + 1000);
    await expect(page.locator('[data-slot="status-bar"]')).toContainText("18:00:01");
    control.set(offline);
    await page.clock.setFixedTime(VISUAL_TIME + 9000);
    await expect(link).toContainText("Link lost");
    await expectDaylightShot(page, "scenarios/s02-link-lost-after-success");
  });

  test("S3 unavailable focuser choices", async ({ page, baseURL }) => {
    await visualRig(page, baseURL!, idleScenario(), "/equipment/focuser");
    await page.getByRole("button", { name: "Add Focuser" }).click();
    await expect(page.getByRole("dialog")).toContainText("Not compiled in this build");
    await expectDaylightShot(page, "scenarios/s03-focuser-unavailable");
  });

  test("S4 exposing with estimated time and driver abort restriction", async ({ page, baseURL }) => {
    await visualRig(
      page,
      baseURL!,
      r50Scenario({ streaming: true, activity: "exposing", progress: 0.3, exposureS: 300 }),
      "/observe?panel=capture",
    );
    await expect(page.locator('[data-slot="capture-tab"]')).toContainText(/Exposing.*90.*300/);
    await expectDaylightShot(page, "scenarios/s04-long-exposure");
  });

  test("S5 relay-only measurements unsupported", async ({ page, baseURL }) => {
    await page.addInitScript(() => sessionStorage.setItem("achernar.relay-rig", "visual-fixture"));
    await visualRig(page, baseURL!, r50Scenario(), "/observe?panel=quality");
    await expect(page.locator('[data-slot="quality-tab"]')).toContainText("Measurements need a direct connection");
    await expectDaylightShot(page, "scenarios/s05a-relay-only");
  });

  for (const state of ["no observation", "AnalysisUnavailable", "EmptyFrame"] as const) {
    test(`S5 ${state}`, async ({ page, baseURL }) => {
      if (state !== "no observation") {
        await page.routeWebSocket(telemetry(baseURL!), (socket) =>
          socket.send(
            JSON.stringify({
              type: "VISION_UPDATE",
              observation: daemonObservation(state, {
                timestamp: new Date(VISUAL_TIME).toISOString(),
                analysis_unavailable_reason: ANALYSIS_REASON,
                background_adu: 0,
                star_count: 0,
                cloud_probability: 0,
                saturation_fraction: 0,
              }),
            }),
          ),
        );
      }
      await visualPreview(page, baseURL!);
      await visualRig(page, baseURL!, r50Scenario(), "/observe?panel=quality");
      await expect(page.locator(viewport)).toHaveAttribute(ready, "receiving");
      await expect(page.locator('[data-slot="quality-tab"]')).toContainText(
        state === "AnalysisUnavailable"
          ? ANALYSIS_REASON
          : state === "EmptyFrame"
            ? "Analysis unavailable · preview format"
            : "Not analysed",
      );
      await expect(page.locator('[data-slot="quality-tab"]')).not.toContainText("0 ADU");
      await expectDaylightShot(page, `scenarios/s05-${identifier(state)}`);
    });
  }

  test("S6 stale link with Stop still reachable", async ({ page, baseURL }) => {
    const rig = r50Scenario({ streaming: false, focuser: true });
    const control = await visualRig(page, baseURL!, rig, "/observe?panel=camera");
    await expect(page.getByRole("button", { name: /Daemon link/ })).toContainText("Link live");
    control.set({ ...rig, statusDelayMs: 6000 });
    await page.clock.setFixedTime(VISUAL_TIME + 6000);
    await expect(page.locator('[data-slot="camera-tab"]')).toContainText("Status stale");
    await expect(page.locator('[data-slot="stop-motion"]').first()).toBeEnabled();
    await expectDaylightShot(page, "scenarios/s06-stale");
  });

  test("S7 unqualified AI is shadow-only", async ({ page, baseURL }) => {
    await page.routeWebSocket(telemetry(baseURL!), (socket) =>
      socket.send(
        JSON.stringify({
          type: "VISION_UPDATE",
          observation: daemonObservation("Valid", {
            timestamp: new Date(VISUAL_TIME).toISOString(),
            fqe_hfr_px: 2.5,
            fqe_model_version: "demo-1",
          }),
        }),
      ),
    );
    await visualRig(page, baseURL!, visualCoc(true), "/intelligence");
    await expect(page.getByRole("row", { name: /COC · Teacher assisted/ })).toContainText("Not eligible");
    await expect(page.getByRole("row", { name: /FQE.+demo-1/ })).toBeVisible();
    await expectDaylightShot(page, "scenarios/s07-shadow-models");
  });

  // S8 is Night-only. night-purity.spec.ts and the Night chart tests gate it.
  test("S10 simulator preview and provenance", async ({ page, baseURL }) => {
    await visualPreview(page, baseURL!);
    await visualRig(page, baseURL!, r50Scenario({ driverId: "sim" }), "/observe");
    await expect(page.locator(viewport)).toHaveAttribute(ready, "receiving");
    await expect(page.locator('[data-slot="provenance"]')).toContainText(/simulator/i);
    await expectDaylightShot(page, "scenarios/s10-simulator");
  });

  test("S11 moving focuser disappears", async ({ page, baseURL }) => {
    const rig = equipmentFixture();
    if (rig.status === "fail") throw new Error("Equipment recording unavailable");
    const live = rig.status;
    const control = await visualRig(
      page,
      baseURL!,
      { ...rig, status: { ...live, focuser: { ...(live.focuser as object), moving: true } } },
      "/equipment/focuser",
    );
    await expect(page.locator('[data-device="focuser"]')).toContainText("Moving");
    await page.clock.setFixedTime(VISUAL_TIME + 1000);
    await expect(page.locator('[data-slot="status-bar"]')).toContainText("18:00:01");
    control.set({
      ...rig,
      status: {
        ...live,
        focuser: null,
        device_health: {
          ...(live.device_health as object),
          focuser: { connected: false, state: "lost", last_error: "timed out" },
        },
      },
    });
    await expect(page.locator('[data-device="focuser"]')).toContainText("Lost");
    await page.clock.setFixedTime(VISUAL_TIME + 2000);
    await expect(page.locator('[data-slot="status-bar"]')).toContainText("18:00:02");
    await expect(
      page
        .locator('[data-slot="banner-slot"]')
        .getByText(/Focuser lost while moving/)
        .first(),
    ).toBeVisible();
    await expectDaylightShot(page, "scenarios/s11-lost-moving-focuser");
  });

  test("S12 clock skew reaches Diagnostics", async ({ page, baseURL }) => {
    await visualPreview(page, baseURL!, 4200);
    await visualRig(page, baseURL!, r50Scenario(), "/observe");
    await expect(page.locator(viewport)).toContainText(/clock/i);
    await page.getByRole("link", { name: "Diagnostics", exact: true }).first().click();
    await expect(page.getByRole("region", { name: "Clock", exact: true })).toContainText(/4\.\d+ s/);
    await expectDaylightShot(page, "scenarios/s12-clock-skew");
  });

  test("S13 late DSLR connection after an indeterminate result", async ({ page, baseURL }) => {
    const control = await visualRig(page, baseURL!, idleScenario(), "/equipment");
    await page.route("**/api/equipment/command/", async (route) => {
      if (route.request().postDataJSON().action !== "equipment.connect") return route.fallback();
      await route.fulfill({ status: 503, json: { error: "Local daemon is not reachable from Django." } });
    });
    await page.getByRole("button", { name: "Add device", exact: true }).click();
    await page.getByRole("button", { name: "DSLR (gphoto2)", exact: true }).click();
    await page.getByRole("button", { name: "Connect manually", exact: true }).click();
    await expect(page.getByRole("dialog")).toContainText("The relay lost the reply");
    await expectDaylightShot(page, "scenarios/s13-indeterminate-connect");
    control.set(r50Scenario({ streaming: false }));
    await expect(page.locator('[data-slot="equipment"]')).toContainText("Verified · late");
    await expectDaylightShot(page, "scenarios/s13-verified-late");
  });

  test("S14 focus authority unknown during a blocked probe", async ({ page, baseURL }) => {
    await installScenario(page, r50Scenario({ streaming: false, focuser: true }), baseURL);
    await page.route("**/api/v1/focus/status", async (route) => {
      await new Promise((resolve) => setTimeout(resolve, 2300));
      await route.abort().catch(() => {});
    });
    await page.goto("/observe/focus?panel=focus", { waitUntil: "commit" });
    await expect(page.locator('[data-slot="focus-run-card"]')).toContainText("A sweep may be running");
    await expectDaylightShot(page, "scenarios/s14-blocked-focus-probe");
  });

  test("S15 viewer crash leaves the shell operating", async ({ page, baseURL }) => {
    await visualRig(page, baseURL!, r50Scenario(), "/observe?__crash=viewer");
    await expect(page.getByText("Viewer failed to render")).toBeVisible();
    await expect(page.getByRole("button", { name: "Reload pane" })).toBeVisible();
    await expectDaylightShot(page, "scenarios/s15-viewer-boundary");
  });

  test("S16 uncertain stream requires reconnect", async ({ page, baseURL }) => {
    await visualRig(
      page,
      baseURL!,
      r50Scenario({ streaming: false, activity: "error", lastError: "PTP I/O error" }),
      "/observe?panel=camera",
    );
    await expect(page.locator('[data-slot="camera-tab"]')).toContainText("Stream state uncertain: reconnect required");
    await expectDaylightShot(page, "scenarios/s16-reconnect-required");
  });
});

for (const size of [
  { width: 320, height: 780 },
  { width: 600, height: 840 },
  { width: 780, height: 760 },
  { width: 1440, height: 900 },
  { width: 2560, height: 1440 },
  { width: 780, height: 360 },
]) {
  const dimension = `${size.width}x${size.height}`;
  test.describe(`S9 ${dimension}`, () => {
    test.use({ viewport: size, hasTouch: size.width === 320 || size.height === 360 });
    test("Observe retains Stop across the responsive shell", async ({ page, baseURL }) => {
      await visualTheme(page);
      await visualPreview(page, baseURL!);
      await visualRig(page, baseURL!, r50Scenario({ focuser: true }), "/observe");
      await expect(page.locator(viewport)).toHaveAttribute(ready, "receiving");
      await expect(page.locator('[data-slot="stop-motion"], [data-slot="floating-stop"] button').first()).toBeEnabled();
      expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBe(size.width);
      await expectDaylightShot(page, `scenarios/s09-observe-${dimension}`);
    });
  });
}
