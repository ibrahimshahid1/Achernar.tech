import { expect, type Page, type WebSocketRoute } from "@playwright/test";
import { test } from "./fixtures/scenarioTheme";

/*
 * Observe viewer (redesign plan M4: 6.1.2, 6.1.9, 6.1.12; scenarios S1 Observe
 * parts, S10, S15). The build points every daemon and relay URL at a closed
 * port (playwright.config.ts); these routes stand in for them:
 * - the relay's POST /api/equipment/command/ answers status, descriptor,
 *   drivers, parameters and snapshots (a browser build uses the relay);
 * - ws://127.0.0.1:9/api/v1/camera/stream sends 960×640 JPEG packets with
 *   current timestamps, like a gphoto2 R50 in MJPEG live view;
 * - ws://127.0.0.1:9/ws/telemetry sends AnalysisUnavailable observations.
 * No request reaches real hardware.
 */

const RELAY = "http://127.0.0.1:9/api/equipment/command/";
const PREVIEW_WS = "ws://127.0.0.1:9/api/v1/camera/stream";
const TELEMETRY_WS = "ws://127.0.0.1:9/ws/telemetry";
const ANALYSIS_REASON = "preview stream format MJPEG is not analysable";

let jpegBase64 = "";

test.beforeAll(async ({ browser }) => {
  // A real 960×640 JPEG, encoded by the browser, so createImageBitmap decodes it.
  const page = await browser.newPage();
  jpegBase64 = await page.evaluate(async () => {
    const canvas = new OffscreenCanvas(960, 640);
    const ctx = canvas.getContext("2d")!;
    ctx.fillStyle = "#101418";
    ctx.fillRect(0, 0, 960, 640);
    for (let i = 0; i < 60; i += 1) {
      ctx.fillStyle = `rgb(${120 + (i % 5) * 25}, ${140 + (i % 3) * 30}, 255)`;
      ctx.beginPath();
      ctx.arc((i * 157) % 960, (i * 89) % 640, 1 + (i % 4), 0, Math.PI * 2);
      ctx.fill();
    }
    const blob = await canvas.convertToBlob({ type: "image/jpeg", quality: 0.85 });
    const bytes = new Uint8Array(await blob.arrayBuffer());
    let binary = "";
    for (const b of bytes) binary += String.fromCharCode(b);
    return btoa(binary);
  });
  await page.close();
});

interface Rig {
  camera: "streaming" | "none" | "idle";
  driverId?: string;
  link?: "ok" | "down";
}

function cameraStatus(rig: Rig) {
  if (rig.camera === "none") return null;
  const streaming = rig.camera === "streaming";
  return {
    name: rig.driverId === "sim" ? "Simulator camera" : "Canon EOS R50",
    connected: true,
    connection_id: "conn-e2e-1",
    driver_id: rig.driverId ?? "gphoto2",
    device_index: 0,
    cooling: false,
    temperature: null,
    status: streaming ? "streaming" : "idle",
    streaming,
    exposing: false,
    last_error: null,
  };
}

function statusBody(rig: Rig) {
  return {
    connected: true,
    daemon_connected: true,
    telemetry_stale: false,
    updated_at: new Date().toISOString(),
    camera: cameraStatus(rig),
    mount: null,
    focuser: null,
    filter_wheel: null,
    busy: { exposing: false },
  };
}

function descriptor(rig: Rig) {
  const streaming = rig.camera === "streaming";
  return {
    connected: true,
    connection_id: "conn-e2e-1",
    name: rig.driverId === "sim" ? "Simulator camera" : "Canon EOS R50",
    driver_id: rig.driverId ?? "gphoto2",
    device_index: 0,
    hardware_id: null,
    activity: streaming ? "streaming" : "idle",
    streaming,
    active_format_index: streaming ? 0 : null,
    operation_id: null,
    exposure_progress: null,
    temperature_c: null,
    cooler_on: null,
    last_error: null,
    // An R50 through gphoto2: streams and takes dedicated stills; no cooler, no thermometer.
    capabilities: {
      supports_stream: true,
      supports_dedicated_still: true,
      supports_exposure_abort: false,
      supports_cooling: false,
      supports_temperature: false,
      supports_hardware_binning: false,
      supports_roi: false,
    },
    formats: [
      { index: 0, format: "MJPEG", width: 960, height: 640, bin: 1, framerate: 30, previewable: true, capture_supported: true, mode: "liveview" },
    ],
    controls: [],
    latest_frame: null,
  };
}

function framePacket(jpeg: Buffer): Buffer {
  const header = Buffer.alloc(20);
  header.writeUInt32LE(960, 0);
  header.writeUInt32LE(640, 4);
  header.writeBigUInt64LE(BigInt(Date.now()), 8);
  header.writeUInt32LE(1, 16);
  return Buffer.concat([header, jpeg]);
}

async function mockRig(page: Page, rig: Rig) {
  const jpeg = Buffer.from(jpegBase64, "base64");
  await page.route(RELAY, async (route) => {
    if (rig.link === "down") {
      await route.fulfill({ status: 503, contentType: "application/json", body: JSON.stringify({ error: "Local daemon is not reachable from Django." }) });
      return;
    }
    const { action } = (route.request().postDataJSON() ?? {}) as { action?: string };
    const payload: unknown =
      action === "equipment.status" ? statusBody(rig)
      : action === "camera.descriptor" ? descriptor(rig)
      : action === "camera.parameters" ? []
      : action === "camera.formats" ? descriptor(rig).formats
      : action === "drivers.capabilities" ? { bridge_version: "e2e", camera: [{ id: "gphoto2", label: "gphoto2", compiled: true, enabled: true }], mount: [], focuser: [] }
      : action === "camera.snapshot" ? { status: "ok", format: "JPEG", mime_type: "image/jpeg", width: 960, height: 640, timestamp: Date.now() / 1000, data_base64: jpegBase64 }
      : {};
    await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify({ ok: true, payload }) });
  });

  await page.routeWebSocket(PREVIEW_WS, (ws: WebSocketRoute) => {
    if (rig.camera !== "streaming") return;
    const timer = setInterval(() => ws.send(framePacket(jpeg)), 33);
    ws.onClose(() => clearInterval(timer));
  });

  await page.routeWebSocket(TELEMETRY_WS, (ws: WebSocketRoute) => {
    const send = () =>
      ws.send(JSON.stringify({
        type: "VISION_UPDATE",
        observation: { timestamp: new Date().toISOString(), status: "AnalysisUnavailable", analysis_unavailable_reason: ANALYSIS_REASON },
      }));
    send();
    const timer = setInterval(send, 1000);
    ws.onClose(() => clearInterval(timer));
  });
}

const viewport = (page: Page) => page.locator("[data-slot='image-viewport']");
const provenance = (page: Page) => page.locator("[data-slot='provenance']");

test.describe("Observe viewer", () => {
  test("S1: a streaming R50 shows its frames with provenance", async ({ page }) => {
    await mockRig(page, { camera: "streaming" });
    await page.goto("/observe");
    await expect(viewport(page)).toHaveAttribute("data-state", "receiving", { timeout: 15_000 });
    await expect(provenance(page)).toContainText("LIVE VIEW · camera JPEG 8-bit · 960×640");
    await expect(provenance(page)).not.toContainText("SIMULATOR");
    await expect(page.locator("[data-slot='frame-age']")).toContainText("frame");
    // Every canvas declares how Night treats it: the WebGL2 one maps itself.
    const canvas = viewport(page).locator("canvas");
    const renderer = await viewport(page).getAttribute("data-renderer");
    if (renderer === "webgl2") await expect(canvas).toHaveAttribute("data-night", "shader");
    else await expect(canvas).not.toHaveAttribute("data-night");
  });

  test("Fit and 100% keys, and Freeze on Space", async ({ page }) => {
    await mockRig(page, { camera: "streaming" });
    await page.goto("/observe");
    await expect(viewport(page)).toHaveAttribute("data-state", "receiving", { timeout: 15_000 });
    const zoom = page.locator("[data-slot='zoom-readout']");
    await expect(zoom).toContainText("Fit");

    await viewport(page).focus();
    await page.keyboard.press("1");
    await expect(zoom).toHaveText("100% (1:1)");
    await page.keyboard.press("f");
    await expect(zoom).toContainText("Fit");
    await page.keyboard.press("+");
    await expect(zoom).not.toContainText("Fit");

    await page.keyboard.press("Space");
    await expect(page.locator("[data-slot='freeze-band']")).toContainText("DISPLAY FROZEN · acquisition continues · 00:0");
    await expect(page.getByRole("button", { name: "Freeze" })).toHaveAttribute("aria-pressed", "true");
    await page.keyboard.press("Space");
    await expect(page.locator("[data-slot='freeze-band']")).toHaveCount(0);
  });

  test("S10: the simulator is named in the provenance", async ({ page }) => {
    await mockRig(page, { camera: "streaming", driverId: "sim" });
    await page.goto("/observe");
    await expect(provenance(page)).toContainText("SIMULATOR", { timeout: 15_000 });
  });

  test("No camera: Off with Open Equipment", async ({ page }) => {
    await mockRig(page, { camera: "none" });
    await page.goto("/observe");
    await expect(viewport(page)).toHaveAttribute("data-state", "no-camera", { timeout: 15_000 });
    await expect(viewport(page)).toContainText("No camera connected");
    await expect(viewport(page).getByRole("button", { name: "Open Equipment" })).toBeVisible();
  });

  test("Live view off: Start live view with the selected format", async ({ page }) => {
    await mockRig(page, { camera: "idle" });
    await page.goto("/observe");
    await expect(viewport(page)).toHaveAttribute("data-state", "live-view-off", { timeout: 15_000 });
    const start = viewport(page).getByRole("button", { name: "Start live view" });
    await expect(start).toBeEnabled();
    await expect(viewport(page)).toContainText("MJPEG · 960×640 · change it in the Camera tab");
  });

  test("No daemon link: Unknown, hardware state unknown", async ({ page }) => {
    await mockRig(page, { camera: "streaming", link: "down" });
    await page.goto("/observe");
    await expect(viewport(page)).toHaveAttribute("data-state", "no-link", { timeout: 15_000 });
    await expect(viewport(page)).toContainText("No daemon link: hardware state unknown");
  });

  test("Focus mode: visual loupe, Analysis unavailable with the daemon's reason, no focuser", async ({ page }) => {
    await mockRig(page, { camera: "streaming" });
    await page.goto("/observe/focus");
    await expect(viewport(page)).toHaveAttribute("data-state", "receiving", { timeout: 15_000 });
    await expect(page.locator("[data-slot='focus-provenance']")).toHaveText("Preview JPEG 960×640 · display-referred · not measured");
    await expect(page.locator("[data-slot='focus-analysis']")).toContainText(`Analysis unavailable: ${ANALYSIS_REASON}`, { timeout: 10_000 });
    await expect(page.locator("[data-slot='focus-tab']")).toContainText("No focuser connected");
    await page.getByRole("button", { name: "400%" }).first().click();
    await expect(page.locator("[data-slot='zoom-readout']")).toHaveText("400%");
  });

  test("S15: a viewer crash keeps the rest of Observe working", async ({ page }) => {
    await mockRig(page, { camera: "streaming" });
    const errors: string[] = [];
    page.on("pageerror", (e) => {
      if (!e.message.includes("Fixture: ")) errors.push(e.message);
    });
    await page.goto("/observe?__crash=viewer");
    await expect(page.getByText("Viewer failed to render")).toBeVisible({ timeout: 15_000 });
    await expect(page.getByText("Hardware state is unchanged.")).toBeVisible();
    // The inspector and toolbar are outside the viewer's boundary.
    await expect(page.getByRole("tab", { name: "Camera" })).toBeVisible();
    await expect(page.getByRole("toolbar", { name: "Observe display" })).toBeVisible();
    await page.getByRole("button", { name: "Reload pane" }).click();
    await expect(viewport(page)).toHaveAttribute("data-state", "receiving", { timeout: 15_000 });
    await expect(page.getByText("Hardware state is unchanged.")).toHaveCount(0);
    expect(errors).toEqual([]);
  });

  test("per-frame main-thread time (plan 9.5)", async ({ page }, testInfo) => {
    await mockRig(page, { camera: "streaming" });
    await page.goto("/observe");
    await expect(viewport(page)).toHaveAttribute("data-state", "receiving", { timeout: 15_000 });
    await page.waitForTimeout(3000);
    const timing = await page.evaluate(() => {
      const median = (xs: number[]) => {
        const s = [...xs].sort((a, b) => a - b);
        return s.length ? s[Math.floor(s.length / 2)] : null;
      };
      const p95 = (xs: number[]) => {
        const s = [...xs].sort((a, b) => a - b);
        return s.length ? s[Math.floor(s.length * 0.95)] : null;
      };
      const upload = performance.getEntriesByName("achernar:preview:upload").map((e) => e.duration);
      const draw = performance.getEntriesByName("achernar:preview:draw").map((e) => e.duration);
      return {
        frames: upload.length,
        uploadMedian: median(upload),
        drawMedian: median(draw),
        uploadP95: p95(upload),
        drawP95: p95(draw),
        renderer: document.querySelector("[data-slot='image-viewport']")?.getAttribute("data-renderer"),
      };
    });
    testInfo.annotations.push({ type: "timing", description: JSON.stringify(timing) });
    console.log(`viewer timing ${JSON.stringify(timing)}`);
    expect(timing.frames).toBeGreaterThan(10);
    // Budget 4 ms per frame on the laptop reference (upload + draw, decode is async).
    expect((timing.uploadMedian ?? 0) + (timing.drawMedian ?? 0)).toBeLessThanOrEqual(4);
  });
});
