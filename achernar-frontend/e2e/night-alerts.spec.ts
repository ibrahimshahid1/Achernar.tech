import { expect, test } from "@playwright/test";
import { installScenario, loadRecording, type Scenario } from "./fixtures/scenarios";

test("Night Critical alerts use the armed tone, vibration and dimmer floor until acknowledgement", async ({ page }) => {
  await page.addInitScript(() => {
    localStorage.setItem("achernar.prefs.v1", JSON.stringify({ theme: "night", nightLevel: 0.4, nightCalibrated: true }));
    const observed = { tones: 0, vibrations: 0 };
    Object.assign(window, { observedNightAlert: observed });
    Object.defineProperty(navigator, "vibrate", { value: () => { observed.vibrations++; return true; } });

    // Observe application gestures without playing sounds on the test host.
    class TestAudioContext {
      currentTime = 0;
      destination = {};
      state = "suspended";
      async resume() { this.state = "running"; }
      async suspend() { this.state = "suspended"; }
      createOscillator() {
        return {
          frequency: { value: 0 },
          connect: (node: unknown) => node,
          disconnect() {},
          addEventListener() {},
          start() { observed.tones++; },
          stop() {},
        };
      }
      createGain() {
        return {
          connect: (node: unknown) => node,
          disconnect() {},
          gain: { setValueAtTime() {}, linearRampToValueAtTime() {} },
        };
      }
    }
    Object.defineProperty(window, "AudioContext", { value: TestAudioContext });
  });

  const { responses } = loadRecording("omnisim-phd2-mock");
  const data = responses.status.body as Record<string, unknown>;
  const scenario: Scenario = {
    name: "Moving OmniSim focuser",
    derived: ["focuser.moving"],
    status: { ...data, focuser: { ...(data.focuser as object), moving: true } },
    replies: { "drivers.capabilities": responses.drivers },
  };
  const control = await installScenario(page, scenario);
  await page.goto("/settings");
  const observed = () => page.evaluate(() => (window as unknown as {
    observedNightAlert: { tones: number; vibrations: number };
  }).observedNightAlert);
  const guard = page.locator("#night-guard");
  const floor = page.getByRole("switch", { name: "Critical alert Night dimmer floor" });
  const vibration = page.getByRole("switch", { name: "Critical alert vibration" });
  await expect(floor).not.toBeChecked();
  await expect(vibration).not.toBeChecked();
  await expect(page.getByText("Tone off", { exact: true })).toBeVisible();
  await expect(guard).toHaveCSS("background-color", "rgb(102, 0, 0)");
  expect(await observed()).toEqual({ tones: 0, vibrations: 0 });

  await page.getByRole("button", { name: "Test tone" }).click();
  await expect(page.getByText("Tone enabled", { exact: true })).toBeVisible();
  expect(await observed()).toEqual({ tones: 1, vibrations: 0 });
  await vibration.click();
  await floor.click();
  const minimum = page.getByRole("slider", { name: "Minimum Night brightness during a Critical alert" });
  for (let n = 0; n < 4; n++) await minimum.press("ArrowRight");
  await expect(minimum).toHaveAttribute("aria-valuenow", "0.6");
  await expect(guard).toHaveCSS("background-color", "rgb(102, 0, 0)");

  control.set({
    ...scenario,
    status: {
      ...data,
      focuser: null,
      device_health: { ...(data.device_health as object), focuser: { connected: false, state: "lost", last_error: "timed out" } },
    },
  });
  const banner = page.locator('[data-slot="shell-banner"][data-level="critical"]');
  await expect(banner).toContainText("Focuser lost while moving");
  await expect(banner.locator('[data-slot="status-chip"]')).toHaveCSS("font-size", "16px");
  await expect(guard).toHaveCSS("background-color", "rgb(153, 0, 0)");
  await expect.poll(observed).toEqual({ tones: 2, vibrations: 1 });
  await banner.getByRole("button", { name: "Acknowledge", exact: true }).click();
  await expect(banner).toHaveCount(0);
  await expect(guard).toHaveCSS("background-color", "rgb(102, 0, 0)");
});
