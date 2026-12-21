import { expect, type Page } from "@playwright/test";
import { daemonObservation, withPlaceholderZeros } from "../src/lib/telemetry/visionObservation.fixtures";
import { test } from "./fixtures/scenarioTheme";
import { ANALYSIS_REASON, installScenario, loadRecording, r50Scenario, TELEMETRY_WS } from "./fixtures/scenarios";

const relay = "**/api/equipment/command/";
const quality = (page: Page) => page.locator("[data-slot=quality-tab]");

test("S2 · Stop is retained after a previously connected focuser loses its link", async ({ page }) => {
  const scenario = r50Scenario({ streaming: false, focuser: true });
  const control = await installScenario(page, scenario);
  await page.goto("/observe?panel=camera");
  const stop = page.getByRole("button", { name: /^Stop motion/ });
  await expect(stop).toBeEnabled();
  control.set({ ...scenario, status: "fail" });
  await expect(page.locator("[data-slot=link-chip]")).toContainText("Link lost", { timeout: 15_000 });
  await expect(stop).toBeEnabled();
  await expect(page.locator("[data-slot=image-viewport]")).toContainText("No daemon link");
  for (const [path, label] of [["/settings", "Settings"], ["/diagnostics", "Diagnostics"]]) {
    await page.getByRole("link", { name: label, exact: true }).first().click();
    await expect(page).toHaveURL(new RegExp(`${path}$`));
    await expect(page.locator("main")).toBeVisible();
  }
});

for (const timeout of ["tunnel pending", "local fallback"] as const) {
  test(`S4 · a 300 s capture with ${timeout} needs its saved bundle to verify`, async ({ page }) => {
    const scenario = r50Scenario({ streaming: false });
    scenario.derived.push("The camera advertises bulb abort and capture recovery from IBR-19. The relay reply is 202 pending or 503 local fallback.");
    const status = scenario.status as { camera: Record<string, unknown> };
    status.camera.capture_actions = ["camera.capture_result", "camera.abort_exposure"];
    const exposing = structuredClone(scenario);
    const exposingCamera = (exposing.status as typeof status).camera;
    Object.assign(exposingCamera, { status: "exposing", exposing: true, exposure_s: 300, exposure_abortable: true });
    const control = await installScenario(page, scenario);
    let requestId: string | undefined;
    let publishBundle = false;
    let captureRequests = 0;
    let lookups = 0;
    const frameId = "00000000-0000-4000-8000-000000000001";
    const captureId = "00000000-0000-4000-8000-000000000002";
    await page.route(relay, async (route) => {
      const { action, payload, wait_seconds } = route.request().postDataJSON();
      if (action === "camera.capture") {
        captureRequests++;
        expect(wait_seconds).toBe(390);
        expect(payload.exposure).toBe(300);
        requestId = payload.client_request_id;
        return timeout === "tunnel pending"
          ? route.fulfill({ status: 202, json: { type: "COMMAND_RESULT", ok: null, pending: true } })
          : route.fulfill({ status: 503, json: { type: "COMMAND_RESULT", ok: false, error: "Local daemon is not reachable from Django." } });
      }
      if (action === "camera.capture_result") {
        lookups++;
        expect(payload.client_request_id).toBe(requestId);
        return route.fulfill({ json: { ok: true, payload: {
          client_request_id: requestId,
          capture_id: captureId,
          status: publishBundle ? "committed" : "processing",
          frame_id: publishBundle ? frameId : null,
          result: publishBundle ? {
            id: frameId, capture_id: captureId, client_request_id: requestId, status: "committed",
            width: 6000, height: 4000, relative_dir: "fixture/bulb-capture", assets: [],
            metadata: { exposure: 300, requested_exposure: 300, shutter: "bulb" },
          } : null,
        } } });
      }
      return route.fallback();
    });

    await page.goto("/observe?panel=capture");
    const panel = page.locator("[data-slot=capture-tab]");
    const exposure = panel.getByRole("spinbutton", { name: "Exposure", exact: true });
    await exposure.fill("300");
    await exposure.press("Enter");
    await panel.getByRole("button", { name: "Capture", exact: true }).click();
    const outcome = panel.locator("[data-slot=command-status]");
    await expect(outcome).toContainText("Checking for a saved capture. Sending again may take another exposure.");
    expect(requestId).toMatch(/^[a-zA-Z0-9_-]{1,64}$/);
    await expect.poll(() => lookups).toBeGreaterThan(0);
    control.set(exposing);
    await expect(panel.getByRole("progressbar", { name: "Exposure, estimated progress" })).toBeVisible();
    // The camera becoming idle again says nothing about whether the frame saved.
    control.set(scenario);
    await expect(panel.getByRole("progressbar", { name: "Exposure, estimated progress" })).toHaveCount(0);
    await expect(outcome).not.toContainText("Verified");
    publishBundle = true;
    await expect(outcome).toContainText("Verified · late", { timeout: 10_000 });
    await expect(panel.getByLabel("Latest capture")).toContainText("fixture/bulb-capture");
    expect(captureRequests).toBe(1);
  });
}

for (const state of ["unsupported relay", "no observation", "AnalysisUnavailable", "EmptyFrame"] as const) {
  test(`S5 · Quality has no numeric placeholder readings for ${state}`, async ({ page }) => {
    const scenario = r50Scenario();
    if (state === "EmptyFrame") {
      const { responses } = loadRecording("omnisim-phd2-mock");
      const status = responses.status.body as { camera: Record<string, unknown> };
      Object.assign(status.camera, { streaming: true, status: "streaming", latest_frame: { format: "Mono16", width: 960, height: 640 } });
      scenario.status = status;
      scenario.replies["camera.descriptor"] = {
        status: 200,
        body: { ...(responses.camera.body as object), streaming: true, active_format_index: 0 },
      };
      scenario.derived.push("Recorded simulator switched to a Mono16 stream; only an EmptyFrame observation arrives.");
    }
    if (state === "unsupported relay") {
      await page.addInitScript(() => sessionStorage.setItem("achernar.relay-rig", "scenario-fixture-rig"));
    }
    await installScenario(page, scenario);
    let subscriptions = 0;
    await page.routeWebSocket(TELEMETRY_WS, (ws) => {
      subscriptions++;
      if (state !== "AnalysisUnavailable" && state !== "EmptyFrame") return;
      const send = () => ws.send(JSON.stringify({
        type: "VISION_UPDATE",
        observation: withPlaceholderZeros(daemonObservation(state, {
          timestamp: new Date().toISOString(),
          ...(state === "AnalysisUnavailable" ? { analysis_unavailable_reason: ANALYSIS_REASON } : {}),
        })),
      }));
      send();
      const timer = setInterval(send, 500);
      ws.onClose(() => clearInterval(timer));
    });
    await page.goto("/observe?panel=quality");
    const label = {
      "unsupported relay": "Measurements need a direct connection to the daemon",
      "no observation": "Not analysed",
      AnalysisUnavailable: `Analysis unavailable: ${ANALYSIS_REASON}`,
      EmptyFrame: "Empty frame",
    }[state];
    await expect(quality(page)).toContainText(label);
    for (const name of ["Background", "Stars detected / used", "Cloud probability", "Saturation"]) {
      await expect(quality(page).getByText(name, { exact: true }).locator("..").locator("dd")).toHaveText("—");
    }
    if (state === "unsupported relay") expect(subscriptions).toBe(0);
    if (state === "EmptyFrame") {
      await page.getByRole("tab", { name: "Trends", exact: true }).click();
      const hfr = page.getByRole("img", { name: /Classical HFR, last 15 minutes/ });
      await expect(hfr.locator("..")).toContainText("No data in this window");
    }
  });
}

test("S16 · a 409 on Start latches reconnect required and gives the refusal", async ({ page }) => {
  await installScenario(page, r50Scenario({ streaming: false }));
  const message = "camera stream state is uncertain; reconnect the camera";
  await page.route(relay, async (route) => {
    if (route.request().postDataJSON().action !== "camera.start_stream") return route.fallback();
    // Django's local fallback retains the daemon status and wraps its error.
    return route.fulfill({ status: 409, json: { type: "COMMAND_RESULT", ok: false, error_code: "camera_reconnect_required", error: message } });
  });
  await page.goto("/observe?panel=camera");
  const panel = page.locator("[data-slot=camera-tab]");
  const start = panel.getByRole("button", { name: "Start live view" });
  await start.click();
  await expect(panel).toContainText("Rejected: camera_reconnect_required");
  await expect(panel).toContainText("Stream state uncertain: reconnect the camera");
  await expect(start).toBeDisabled();
  await expect(panel.getByRole("button", { name: "Reconnect" })).toBeVisible();
});
