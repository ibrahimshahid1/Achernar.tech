import { expect, type Page } from "@playwright/test";
import { cocFixture } from "./coc";
import { FRAME_JPEG, framePacket, installScenario, type Scenario } from "./scenarios";

export const VISUAL_TIME = Date.parse("2026-12-21T18:00:00.000Z");
export const VISUAL_SIZES = [
  { width: 360, height: 780 },
  { width: 840, height: 1024 },
  { width: 1180, height: 760 },
  { width: 1920, height: 1080 },
] as const;

export async function visualTheme(page: Page, theme = "daylight") {
  await page.clock.setFixedTime(VISUAL_TIME);
  await page.addInitScript((value) => {
    localStorage.setItem("achernar.prefs.v1", JSON.stringify({ theme: value, nightCalibrated: true, nightLevel: 1 }));
  }, theme);
}

/** The same JPEG for every frame, with an explicit timestamp on the fixture clock. */
export async function visualPreview(page: Page, origin: string, clockOffset = 0) {
  await page.routeWebSocket(`${origin.replace(/^http/, "ws")}/api/v1/camera/stream`, (socket) => {
    let step = 0;
    const send = () => socket.send(framePacket(FRAME_JPEG, VISUAL_TIME + clockOffset + step++));
    send();
    const timer = setInterval(send, 33);
    socket.onClose(() => clearInterval(timer));
  });
}

export function visualCoc(raw = false) {
  const { scenario, sample, camera } = cocFixture(true);
  sample.source_timestamp = VISUAL_TIME / 1000;
  sample.received_at = new Date(VISUAL_TIME).toISOString();
  if (raw) camera.latest_frame.format = "Mono16";
  return scenario;
}

export async function visualRig(page: Page, origin: string, scenario: Scenario, path: string) {
  const control = await installScenario(page, scenario, origin);
  await page.goto(path, { waitUntil: "commit" });
  return control;
}

export async function expectDaylightShot(page: Page, name: string) {
  await expect(page.locator("html")).toHaveAttribute("data-theme", "daylight");
  await page.evaluate(() => document.fonts.ready.then(() => undefined));
  await expect(page).toHaveScreenshot(`${name}.png`);
}
