import { expect, type Page } from "@playwright/test";
import { test } from "./fixtures/scenarioTheme";
import { analysisUnavailableFeed, idleScenario, installScenario, r50Scenario, streamFrames, type Scenario } from "./fixtures/scenarios";
import { channelMax } from "./fixtures/png";

/*
 * The M4 scenarios on /observe (redesign plan 9.1 M4 row, 9.2): S1 (Observe
 * parts), S2, S4, S6, S8 (purity; chart checks are M6), S10, S12 and S16.
 * S9 and S15 live in shell.spec.ts and observe-viewer.spec.ts.
 *
 * Every scenario starts from a recording of the real daemon (idle, or the
 * R50 streaming; e2e/fixtures/recorded) and lists the fields it changed.
 * Nothing reaches real hardware: the build points the daemon and relay at a
 * closed port.
 */

const viewport = (page: Page) => page.locator("[data-slot='image-viewport']");
const linkChip = (page: Page) => page.locator("[data-slot='link-chip']");
const statusBar = (page: Page) => page.locator("[data-slot='status-bar']");
const stop = (page: Page) => page.locator("[data-slot='stop-motion']");
const cameraTab = (page: Page) => page.locator("[data-slot='camera-tab']");
const captureTab = (page: Page) => page.locator("[data-slot='capture-tab']");

/** Text with the narrow and ordinary no-break spaces the formatters use, as plain spaces. */
const plain = (text: string | null) => (text ?? "").replace(/[\u202f\u00a0]/g, " ");

async function open(page: Page, scenario: Scenario, url = "/observe") {
  const control = await installScenario(page, scenario);
  await page.goto(url);
  return control;
}

test.describe("S1: R50 only", () => {
  test("live view with provenance, no motion devices, only the camera in the status bar", async ({ page }) => {
    await streamFrames(page);
    await analysisUnavailableFeed(page);
    await open(page, r50Scenario());
    await expect(viewport(page)).toHaveAttribute("data-state", "receiving", { timeout: 15_000 });
    await expect(page.locator("[data-slot='provenance']")).toContainText("LIVE VIEW · camera JPEG 8-bit · 960×640");
    await expect(stop(page)).toBeDisabled();
    await expect(page.locator("[data-slot='stop-motion-reason']")).toContainText("No motion devices connected");
    // Configured devices only (plan 5.5): the daemon's placeholder health entries are not devices.
    await expect(statusBar(page)).toContainText("Camera");
    for (const absent of ["Mount", "Focuser", "Filter wheel"]) await expect(statusBar(page)).not.toContainText(absent);
  });

  test("the Camera tab shows the body's ISO and shutter by label, and never keep_images", async ({ page }) => {
    await streamFrames(page);
    await open(page, r50Scenario(), "/observe?panel=camera");
    const tab = cameraTab(page);
    await expect(tab).toContainText("Canon EOS R50", { timeout: 15_000 });
    // As recorded: ISO choice 1 ("100"), shutter choice 16 ("1").
    await expect(tab.getByRole("combobox", { name: "ISO" })).toHaveText("100");
    await expect(tab.getByRole("combobox", { name: "Shutter speed" })).toHaveText("1");
    await tab.getByRole("button", { name: "Advanced" }).click();
    await expect(tab.getByRole("combobox", { name: "Capture target" })).toHaveText("Memory card");
    await expect(tab).not.toContainText(/keep.images/i);
  });

  test("S3 · Focus mode offers the visual loupe and gates autofocus without a focuser", async ({ page }) => {
    await streamFrames(page);
    await analysisUnavailableFeed(page);
    await open(page, r50Scenario(), "/observe/focus?panel=focus");
    await expect(page.locator("[data-slot='focus-analysis']")).toContainText("Analysis unavailable", { timeout: 15_000 });
    await expect(page.locator("[data-slot='focus-tab']")).toContainText("No focuser connected");
    await expect(page.locator("[data-slot='focus-tab']")).not.toContainText("HFR");
    const runCard = page.locator("[data-slot=focus-run-card]");
    await expect(runCard).toContainText("No focuser connected");
    await expect(runCard.getByRole("button", { name: "Start autofocus" })).toBeDisabled();
    await page.getByRole("button", { name: "400%" }).first().click();
    await expect(page.locator("[data-slot=zoom-readout]")).toHaveText("400%");
  });
});

test.describe("S2: offline", () => {
  test("from page load: Not connected, hardware state unknown, the shell keeps working", async ({ page }) => {
    await open(page, { ...idleScenario(), status: "fail" });
    await expect(linkChip(page)).toContainText("Not connected", { timeout: 15_000 });
    await expect(viewport(page)).toContainText("No daemon link");
    await expect(stop(page)).toBeDisabled();
    // Theme and palette keep working.
    await page.keyboard.press("ControlOrMeta+k");
    await expect(page.getByRole("dialog", { name: "Command palette" })).toBeVisible();
  });

  test("after an earlier success: the link is lost and no value shows as live", async ({ page }) => {
    const frames = await streamFrames(page);
    const control = await open(page, r50Scenario());
    await expect(linkChip(page)).toContainText("Link live", { timeout: 15_000 });
    await expect(viewport(page)).toHaveAttribute("data-state", "receiving", { timeout: 15_000 });
    // The daemon goes away: status and preview both stop.
    control.set({ ...r50Scenario(), status: "fail" });
    frames.stop();
    await expect(linkChip(page)).toContainText(/Link lost|Lost/, { timeout: 15_000 });
    // The last frame clears after 3 s without a fresh one (plan 6.1.12).
    await expect(viewport(page)).not.toHaveAttribute("data-state", "receiving", { timeout: 10_000 });
  });
});

test.describe("S4: long exposure", () => {
  test("estimated progress; Abort exposure and Stop live view disabled with their reasons", async ({ page }) => {
    await open(page, r50Scenario({ streaming: true, activity: "exposing", progress: 0.3, exposureS: 300 }), "/observe?panel=capture");
    const tab = captureTab(page);
    await expect.poll(async () => plain(await tab.textContent()), { timeout: 15_000 }).toContain("Exposing · est. 90 of 300 s");
    const abort = tab.getByRole("button", { name: "Abort exposure" });
    await expect(abort).toBeDisabled();
    await expect.poll(async () => plain(await tab.textContent())).toContain("Not supported by this camera driver");

    await page.goto("/observe?panel=camera");
    const stopLiveView = cameraTab(page).getByRole("button", { name: "Stop live view" });
    await expect(stopLiveView).toBeDisabled({ timeout: 15_000 });
    await expect(cameraTab(page)).toContainText("Cannot stop during an exposure");
  });
});

test.describe("S6: relay stale", () => {
  test("slow status: Stale, commands disabled with Status stale, Stop stays enabled", async ({ page }) => {
    const scenario = r50Scenario({ streaming: false, focuser: true });
    const control = await open(page, scenario, "/observe?panel=camera");
    await expect(linkChip(page)).toContainText("Link live", { timeout: 15_000 });
    await expect(stop(page)).toBeEnabled();
    control.set({ ...scenario, statusDelayMs: 6000 });
    await expect(linkChip(page)).toContainText(/stale/i, { timeout: 15_000 });
    await expect(stop(page)).toBeEnabled();
    await expect(cameraTab(page)).toContainText("Status stale");
  });
});

test.describe("S8: Night purity on Observe (charts: M6)", () => {
  for (const level of [1, 0.4]) {
    test(`level ${level}: no green or blue in any pixel`, async ({ page }) => {
      await page.addInitScript((l) => localStorage.setItem("achernar.prefs.v1", JSON.stringify({ theme: "night", nightLevel: l, nightCalibrated: true })), level);
      await streamFrames(page);
      await open(page, r50Scenario());
      await expect(viewport(page)).toHaveAttribute("data-state", "receiving", { timeout: 15_000 });
      await expect(page.locator("body")).toHaveCSS("font-weight", "500");
      const smallText = await page.evaluate(() => {
        const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
        const offenders: string[] = [];
        while (walker.nextNode()) {
          const node = walker.currentNode;
          const parent = node.parentElement;
          const text = node.textContent?.trim();
          if (!parent || !text || parent.closest(".sr-only,script,style")) continue;
          const style = getComputedStyle(parent);
          if (style.visibility !== "visible" || parseFloat(style.fontSize) >= 12) continue;
          const range = document.createRange();
          range.selectNodeContents(node);
          if ([...range.getClientRects()].some((rect) => rect.width > 1 && rect.height > 1)) {
            offenders.push(`${style.fontSize}: ${text.slice(0, 60)}`);
          }
        }
        return offenders;
      });
      expect(smallText).toEqual([]);
      const max = channelMax(await page.screenshot());
      expect({ g: max.g, b: max.b }).toEqual({ g: 0, b: 0 });
      expect(max.r).toBeGreaterThan(0);
    });
  }
});

test.describe("S10: simulator", () => {
  test("a persistent Simulator marker in provenance and the Camera tab", async ({ page }) => {
    await streamFrames(page);
    await open(page, r50Scenario({ driverId: "sim" }), "/observe?panel=camera");
    await expect(page.locator("[data-slot='provenance']")).toContainText("SIMULATOR", { timeout: 15_000 });
    await expect(cameraTab(page)).toContainText(/simulator/i);
  });
});

test.describe("S12: clock skew", () => {
  test("frames 4.2 s ahead of this device's clock are named, not shown as live", async ({ page }) => {
    await streamFrames(page, { offsetMs: 4200 });
    await open(page, r50Scenario());
    await expect.poll(async () => plain(await viewport(page).textContent()), { timeout: 20_000 }).toContain("Timestamps are 4.2 s off this device's clock");
  });
});

test.describe("S16: reconnect required", () => {
  test("Serious with Reconnect; Start live view and Capture disabled with the reason", async ({ page }) => {
    await open(page, r50Scenario({ streaming: false, activity: "error", lastError: "PTP I/O error" }), "/observe?panel=camera");
    const tab = cameraTab(page);
    await expect(tab).toContainText("Stream state uncertain: reconnect required", { timeout: 15_000 });
    await expect(tab).toContainText("PTP I/O error");
    await expect(tab.getByRole("button", { name: "Reconnect" })).toBeVisible();
    await expect(tab.getByRole("button", { name: "Start live view" })).toBeDisabled();

    await page.goto("/observe?panel=capture");
    await expect(captureTab(page).getByRole("button", { name: "Capture" })).toBeDisabled({ timeout: 15_000 });
    await expect(captureTab(page)).toContainText("reconnect required");
  });
});
