import { expect } from "@playwright/test";
import { test } from "./fixtures/scenarioTheme";
import {
  analysisUnavailableFeed,
  ANALYSIS_REASON,
  installScenario,
  r50Scenario,
  streamFrames,
  TELEMETRY_WS,
  loadRecording,
} from "./fixtures/scenarios";
import { channelMax } from "./fixtures/png";
import { daemonObservation } from "../src/lib/telemetry/visionObservation.fixtures";

test("Start live view inside the viewport reaches the camera command", async ({ page }) => {
  const ctl = await installScenario(page, r50Scenario({ streaming: false }));
  await page.goto("/observe");
  await page.locator("[data-slot=image-viewport]").getByRole("button", { name: "Start live view" }).click();
  await expect.poll(() => ctl.sent.filter((x) => x.action === "camera.start_stream").length).toBe(1);
});

test("Display samples preview values, freezes, pins a pixel and edits overlays", async ({ page }) => {
  await installScenario(page, r50Scenario());
  await streamFrames(page);
  await page.goto("/observe?panel=display");
  const panel = page.locator("[data-slot=display-tab]");
  const viewport = page.locator("[data-slot=image-viewport]");
  await expect(panel).toContainText("2×/s");
  await panel.getByRole("button", { name: "G", exact: true }).click();
  await panel.getByRole("button", { name: "Linear" }).click();
  await expect(panel.getByRole("img")).toHaveAccessibleName(/G histogram, 256 bins, log/);
  await viewport.click();
  await expect(panel).toContainText(/RGB \d+ \d+ \d+/);
  await panel.getByRole("button", { name: "Clear pinned point" }).click();
  await panel.getByRole("button", { name: "Crosshair" }).click();
  await panel.getByRole("spinbutton", { name: "Radius px" }).fill("32");
  await expect(viewport.locator("[data-slot=crosshair] circle")).toHaveAttribute("r", "32");
  await viewport.focus();
  await page.keyboard.press("Space");
  await expect(panel).toContainText("Frozen");
  await page.keyboard.press("Space");
  await expect(panel).toContainText("2×/s");
  const manual = panel.getByRole("button", { name: "Manual" });
  if (await manual.isEnabled()) {
    await panel.getByRole("button", { name: "Boost", exact: true }).click();
    await panel.getByRole("button", { name: "Lock Boost", exact: true }).click();
    await expect(panel.getByRole("button", { name: "Unlock Boost" })).toBeVisible();
    await manual.click();
    await panel.getByRole("spinbutton", { name: "Mid %" }).fill("35");
    await expect(panel.getByRole("slider", { name: "Mid % slider" })).toHaveValue("35");
    await expect(viewport).toContainText("stretch: Manual");
    await panel.getByRole("button", { name: "Reset" }).click();
    await expect(viewport).toContainText("stretch: Off");
  } else await expect(panel).toContainText("stretch unavailable");
});

for (const level of [1, 0.4]) {
  test("S8 · Night histogram, manual controls and Quality at " + level, async ({ page }) => {
    await page.addInitScript(
      (l) =>
        localStorage.setItem(
          "achernar.prefs.v1",
          JSON.stringify({ theme: "night", nightLevel: l, nightCalibrated: true }),
        ),
      level,
    );
    await installScenario(page, r50Scenario());
    await streamFrames(page);
    await analysisUnavailableFeed(page);
    await page.goto("/observe?panel=display");
    const display = page.locator("[data-slot=display-tab]");
    await expect(display).toContainText("Sampled");
    const manual = display.getByRole("button", { name: "Manual" });
    if (await manual.isEnabled()) await manual.click();
    await display.getByRole("button", { name: "B", exact: true }).click();
    const histogram = page.getByRole("img", { name: /B histogram/ });
    await expect(histogram).toBeVisible();
    const inCanvas = await histogram.evaluate((el) => {
      const c = el as HTMLCanvasElement;
      const pixels = c.getContext("2d")!.getImageData(0, 0, c.width, c.height).data;
      let red = 0,
        other = 0;
      for (let i = 0; i < pixels.length; i += 4) {
        red = Math.max(red, pixels[i]);
        other = Math.max(other, pixels[i + 1], pixels[i + 2]);
      }
      return { red, other };
    });
    expect(inCanvas.other).toBe(0);
    expect(inCanvas.red).toBeGreaterThanOrEqual(190);
    expect(channelMax(await page.screenshot())).toMatchObject({ g: 0, b: 0 });
    await page.getByRole("tab", { name: "Quality" }).click();
    await expect(page.locator("[data-slot=quality-tab]")).toContainText(ANALYSIS_REASON);
    expect(channelMax(await page.screenshot())).toMatchObject({ g: 0, b: 0 });
  });
}

test("Display falls back to 1 Hz without OffscreenCanvas", async ({ page }) => {
  await page.addInitScript(() => {
    Object.defineProperty(window, "OffscreenCanvas", { value: undefined });
  });
  await installScenario(page, r50Scenario());
  await streamFrames(page);
  await page.goto("/observe?panel=display");
  await expect(page.locator("[data-slot=display-tab]")).toContainText("1×/s");
});

test("S1/S5 · R50 preview shows the daemon reason and no zero measurements", async ({ page }) => {
  await installScenario(page, r50Scenario());
  await analysisUnavailableFeed(page);
  await page.goto("/observe?panel=quality");
  const panel = page.locator("[data-slot=quality-tab]");
  await expect(panel).toContainText(ANALYSIS_REASON);
  await expect(panel).not.toContainText(/0 ADU|0 \/ 0|0\.00 px/);
  await expect(panel.getByText("Background", { exact: true }).locator("..").locator("dd")).toHaveText("—");
  await panel.getByRole("link", { name: /loupe/ }).click();
  await expect(page).toHaveURL(/observe\/focus/);
});

test("S7 · Mono16 separates classical measurements from shadow FQE, then blanks stale readings", async ({ page }) => {
  const { responses: r } = loadRecording("omnisim-phd2-mock");
  // Recorded OmniSim idle camera switched to its advertised first Mono16 format.
  const state = structuredClone(r.status.body) as { camera: Record<string, unknown> };
  Object.assign(state.camera, { streaming: true, status: "streaming" });
  const scenario = r50Scenario();
  scenario.derived.push(
    "OmniSim first Mono16 format streaming, Valid telemetry with prototype FQE, solver unavailable",
  );
  scenario.status = state;
  scenario.replies["camera.descriptor"] = {
    status: 200,
    body: { ...(r.camera.body as object), streaming: true, active_format_index: 0 },
  };
  scenario.replies["GET platesolve/status"] = {
    status: 200,
    body: { available: false, unavailable_reason: "ASTAP unavailable" },
  };
  await installScenario(page, scenario);
  await page.routeWebSocket(TELEMETRY_WS, (ws) =>
    ws.send(
      JSON.stringify({
        type: "VISION_UPDATE",
        observation: daemonObservation("Valid", {
          timestamp: new Date().toISOString(),
          fqe_hfr_px: 2.8,
          fqe_sigma_log_hfr: 0.1,
          fqe_model_version: "1.1.0",
          fqe_prototype: true,
        }),
      }),
    ),
  );
  await page.goto("/observe?panel=quality");
  const panel = page.locator("[data-slot=quality-tab]");
  for (const text of ["2.10 px", "2.80 px", "SHADOW", "Model spread", "2.53–3.09 px", "Prototype", "ASTAP unavailable"])
    await expect(panel).toContainText(text);
  await expect(panel).toContainText("Measurement stale", { timeout: 6000 });
  await expect(panel).not.toContainText("2.10 px");
});

test("Plate solve submits the committed frame once and rejects unrelated coordinates", async ({ page }) => {
  const s = r50Scenario({ streaming: false });
  s.derived.push("Committed frame with an unrelated previous solve, then a successful manual solve");
  s.replies["GET platesolve/status"] = {
    status: 200,
    body: {
      available: true,
      busy: false,
      solver: "astap",
      last_solve: { frame_id: "another-frame", ra_deg: 123.45, dec_deg: 5.55 },
    },
  };
  s.replies["POST platesolve/solve"] = {
    status: 200,
    body: {
      frame_id: "test-frame",
      success: true,
      solution: { ra_deg: 71.25, dec_deg: -23.5, pixel_scale_arcsec: 2.5 },
    },
  };
  const ctl = await installScenario(page, s);
  await page.addInitScript(() => {
    const result = {
      id: "test-frame",
      capture_id: "attempt-id",
      width: 800,
      height: 600,
      status: "committed",
      assets: [],
      metadata: { exposure: 1 },
      relative_dir: "fixture",
    };
    sessionStorage.setItem("achernar.captures.v1", JSON.stringify([{ id: result.id, at: Date.now(), result }]));
  });
  await page.goto("/observe?panel=capture");
  const solve = page.locator("[data-slot=plate-solve]");
  await expect(solve).toContainText("No matching solve reported");
  await expect(solve).not.toContainText("123.45");
  await page.getByRole("button", { name: "Solve this capture" }).click();
  await expect(solve).toContainText("J2000 · RA 71.25000° · Dec -23.50000°");
  await page.getByRole("tab", { name: "Quality" }).click();
  await expect(solve).toContainText("71.25000°");
  expect(ctl.sent.filter((x) => x.action === "POST platesolve/solve")).toEqual([
    { action: "POST platesolve/solve", payload: { frame_id: "test-frame" } },
  ]);
});
