import { expect, type Page } from "@playwright/test";
import { scenarioTheme, test } from "./fixtures/scenarioTheme";
import { installScenario, r50Scenario } from "./fixtures/scenarios";

// M4 acceptance for the application shell (redesign plan 5.2 to 5.7, 6.0,
// 9.1 M4 row, 9.4): navigation by window class, no horizontal scroll at the
// design sizes, the palette, G chords and Shift+N by keyboard alone, the
// editable guard, the offline state, routes, and Stop motion.
//
// The build points every daemon and relay URL at a closed port
// (playwright.config.ts), so the shell starts offline. Tests that need a
// daemon answer the relay with page.route.

const RELAY = "**/api/equipment/command/";
const CORS = { "access-control-allow-origin": "*", "access-control-allow-headers": "*", "access-control-allow-methods": "GET, POST, OPTIONS" };

/** Start every test from empty storage, so prefs (theme, last workspace) do not leak between tests. */
async function freshStorage(page: Page, prefs?: Record<string, unknown>) {
  const theme = scenarioTheme(test.info());
  await page.addInitScript((value) => {
    if (sessionStorage.getItem("__shell_e2e_seeded")) return;
    sessionStorage.setItem("__shell_e2e_seeded", "1");
    localStorage.clear();
    if (value) localStorage.setItem("achernar.prefs.v1", JSON.stringify(value));
  }, theme ? { theme, nightCalibrated: true, ...prefs } : prefs ?? null);
}

/** A relay that answers equipment.status with `status` and every other action with ok. */
async function relay(page: Page, status: Record<string, unknown>, sent: string[] = []) {
  await page.route(RELAY, async (route) => {
    const request = route.request();
    if (request.method() === "OPTIONS") {
      await route.fulfill({ status: 204, headers: CORS });
      return;
    }
    const { action } = (request.postDataJSON() ?? {}) as { action?: string };
    if (action) sent.push(action);
    const payload = action === "equipment.status" ? status : {};
    await route.fulfill({ status: 200, headers: CORS, contentType: "application/json", body: JSON.stringify({ ok: true, payload }) });
  });
}

const MOUNT_CONNECTED = {
  connected: true,
  daemon_connected: true,
  daemon_id: "fixture-rig",
  camera: null,
  mount: { connected: true, tracking: false, ra: null, dec: null, slewing: false, parked: false },
  focuser: null,
  device_health: { mount: { connected: true, status: "connected" } },
};

async function navKind(page: Page): Promise<string | null> {
  return page.evaluate(() => {
    const navs = [...document.querySelectorAll<HTMLElement>("[data-shell-nav]")].filter((el) => {
      const r = el.getBoundingClientRect();
      return r.width > 0 && r.height > 0;
    });
    return navs.map((el) => el.dataset.shellNav).join(",") || null;
  });
}

test.describe("S9 · navigation by window class (plan 5.3)", () => {
  const cases: Array<{ width: number; height: number; nav: string | null; statusBar: boolean; menu: boolean }> = [
    { width: 1600, height: 1000, nav: "sidebar", statusBar: true, menu: false },
    { width: 1200, height: 800, nav: "sidebar", statusBar: true, menu: false },
    { width: 1199, height: 800, nav: "rail", statusBar: true, menu: false },
    { width: 840, height: 800, nav: "rail", statusBar: true, menu: false },
    { width: 839, height: 800, nav: "rail", statusBar: false, menu: false },
    { width: 600, height: 800, nav: "rail", statusBar: false, menu: false },
    { width: 599, height: 800, nav: "bottom", statusBar: false, menu: false },
    { width: 360, height: 780, nav: "bottom", statusBar: false, menu: false },
    { width: 780, height: 360, nav: null, statusBar: false, menu: true },
  ];
  for (const c of cases) {
    test(`${c.width}×${c.height}: ${c.nav ?? "no nav, menu button"}`, async ({ page }) => {
      await freshStorage(page);
      await page.setViewportSize({ width: c.width, height: c.height });
      await page.goto("/settings");
      await expect(page.locator("main#workspace")).toBeVisible();
      await expect.poll(() => navKind(page)).toBe(c.nav);
      await expect(page.locator('[data-slot="status-bar"]')).toHaveCount(c.statusBar ? 1 : 0);
      await expect(page.locator('[data-slot="nav-menu-button"]')).toHaveCount(c.menu ? 1 : 0);
      if (c.menu) {
        await page.locator('[data-slot="nav-menu-button"]').click();
        await expect(page.locator('[data-shell-nav="sheet"]')).toBeVisible();
      }
    });
  }

  test("Ctrl/Cmd+B collapses the sidebar to its rail and remembers it", async ({ page }) => {
    await freshStorage(page);
    await page.goto("/observe");
    const sidebar = page.locator('[data-slot="sidebar"]');
    await expect(sidebar).toHaveAttribute("data-state", "expanded");
    await page.keyboard.press("Control+b");
    await expect(sidebar).toHaveAttribute("data-state", "collapsed");
    const stored = await page.evaluate(() => JSON.parse(localStorage.getItem("achernar.prefs.v1") ?? "{}").sidebarCollapsed);
    expect(stored).toBe(true);
    await page.reload();
    await expect(page.locator('[data-slot="sidebar"]')).toHaveAttribute("data-state", "collapsed");
    await page.keyboard.press("Control+b");
    await expect(page.locator('[data-slot="sidebar"]')).toHaveAttribute("data-state", "expanded");
  });
});

test.describe("S9 · collapsed sidebar on a coarse pointer", () => {
  test.use({ isMobile: true, hasTouch: true, viewport: { width: 1280, height: 800 } });

  test("its icon rail fits the 44 px targets (the M3 lab finding)", async ({ page }) => {
    await freshStorage(page, { sidebarCollapsed: true });
    await page.goto("/settings");
    expect(await page.evaluate(() => matchMedia("(pointer: coarse)").matches)).toBe(true);
    const container = page.locator('[data-slot="sidebar-container"]');
    await expect(page.locator('[data-slot="sidebar"]')).toHaveAttribute("data-state", "collapsed");
    const rail = (await container.boundingBox())!;
    const buttons = container.locator('[data-slot="sidebar-menu-button"]');
    const count = await buttons.count();
    expect(count).toBeGreaterThan(0);
    for (let i = 0; i < count; i++) {
      const box = (await buttons.nth(i).boundingBox())!;
      expect(box.width, `button ${i}`).toBeGreaterThanOrEqual(44);
      expect(box.height, `button ${i}`).toBeGreaterThanOrEqual(44);
      expect(box.x, `button ${i}`).toBeGreaterThanOrEqual(rail.x);
      expect(box.x + box.width, `button ${i}`).toBeLessThanOrEqual(rail.x + rail.width);
    }
    await expect(page.locator('[data-slot="status-bar"] button')).toHaveCount(0);
  });
});

test.describe("S9 · no horizontal scroll (plan 6.0)", () => {
  const sizes: Array<[number, number]> = [[320, 640], [360, 780], [600, 800], [780, 760], [780, 360], [840, 800], [1180, 760], [1440, 900], [1920, 1080], [2560, 1440]];
  for (const [width, height] of sizes) for (const rig of ["offline", "live rig"] as const) {
    test(`${width}×${height}, ${rig}`, async ({ page }) => {
      await freshStorage(page);
      if (rig === "live rig") await installScenario(page, r50Scenario({ focuser: true }));
      await page.setViewportSize({ width, height });
      for (const path of ["/settings", "/overview", "/plan"]) {
        await page.goto(path);
        await expect(page.locator("main#workspace")).toBeVisible();
        if (rig === "live rig") {
          await expect(page.locator('[data-slot="link-chip"]')).toContainText("Link live");
          const stop = page.getByRole("button", { name: /^Stop motion/ });
          await expect(stop).toBeEnabled();
          await expect(stop).toBeInViewport();
        }
        const overflow = await page.evaluate(() => {
          const out: string[] = [];
          const doc = document.documentElement;
          if (doc.scrollWidth > window.innerWidth) out.push(`document ${doc.scrollWidth} > ${window.innerWidth}`);
          for (const el of document.querySelectorAll<HTMLElement>('[data-slot="shell-header"], [data-slot="status-bar"], [data-shell-nav], [data-slot="banner-slot"]')) {
            if (el.scrollWidth > el.clientWidth + 1) out.push(`${el.dataset.slot ?? el.dataset.shellNav} scrollWidth ${el.scrollWidth} > ${el.clientWidth}`);
          }
          // Nothing in the header may sit past the right edge (clipped, not scrolled).
          for (const el of document.querySelectorAll<HTMLElement>('[data-slot="shell-header"] *')) {
            const r = el.getBoundingClientRect();
            if (r.width > 0 && r.right > window.innerWidth + 0.5) out.push(`header child ${el.tagName.toLowerCase()}.${el.dataset.slot ?? ""} ends at ${Math.round(r.right)}`);
          }
          return out;
        });
        expect(overflow, `${path} at ${width}×${height}`).toEqual([]);
      }
    });
  }
});

test.describe("keyboard alone (plan 5.7, 9.1)", () => {
  test("the palette opens with Ctrl/Cmd+K and runs a navigation action", async ({ page }) => {
    await freshStorage(page);
    await page.goto("/observe");
    await expect(page.getByRole("main")).toBeVisible();
    await page.keyboard.press("Control+k");
    const palette = page.getByRole("dialog", { name: "Command palette" });
    await expect(palette).toBeVisible();
    await page.keyboard.type("Open Settings");
    await page.keyboard.press("Enter");
    await expect(page).toHaveURL(/\/settings$/);
    await expect(palette).toBeHidden();
    // Disabled actions are listed with their reason.
    await page.keyboard.press("Control+k");
    await page.keyboard.type("Stop motion");
    await expect(page.locator('[data-action="motion.stop"]')).toContainText("No motion devices connected");
    await page.keyboard.press("Escape");
    await expect(palette).toBeHidden();
  });

  test("G chords go to workspaces", async ({ page }) => {
    await freshStorage(page);
    await page.goto("/settings");
    await page.locator("body").click({ position: { x: 5, y: 300 } });
    await page.keyboard.press("g");
    await page.keyboard.press("e");
    await expect(page).toHaveURL(/\/equipment$/);
    await page.keyboard.press("g");
    await page.keyboard.press("o");
    await expect(page).toHaveURL(/\/observe$/);
    await page.keyboard.press("g");
    await page.keyboard.press("p");
    await expect(page).toHaveURL(/\/plan$/);
    await expect(page.locator('[data-slot="plan"]').getByRole("heading", { name: "Tonight" })).toBeVisible();
  });

  test("Shift+N enters Night; a second press within 3 s leaves; a later first press only arms", async ({ page }) => {
    await freshStorage(page, { nightCalibrated: true });
    await page.goto("/settings");
    const html = page.locator("html");
    await expect(html).toHaveAttribute("data-theme", "graphite");
    await page.keyboard.press("Shift+N");
    await expect(html).toHaveAttribute("data-theme", "night");
    await page.keyboard.press("Shift+N");
    await expect(html).toHaveAttribute("data-theme", "graphite");

    await page.keyboard.press("Shift+N");
    await expect(html).toHaveAttribute("data-theme", "night");
    await page.waitForTimeout(3200);
    await page.keyboard.press("Shift+N");
    await expect(html).toHaveAttribute("data-theme", "night");
    await expect(page.locator('[data-slot="shell-notice"]')).toHaveText(/Press again to leave Night/);
    await page.keyboard.press("Shift+N");
    await expect(html).toHaveAttribute("data-theme", "graphite");
  });

  test("first Night use shows the calibration line", async ({ page }) => {
    await freshStorage(page);
    await page.goto("/settings");
    await expect(page.getByRole("main")).toBeVisible();
    await page.keyboard.press("Shift+N");
    const prompt = page.locator('[data-slot="night-calibration"]');
    await expect(prompt).toContainText("Set screen brightness to minimum, then adjust the dimmer until text is just readable.");
    await prompt.getByRole("button", { name: "Done" }).click();
    await expect(prompt).toHaveCount(0);
  });

  test('typing "NGC 7000" in a text field triggers no shortcut', async ({ page }) => {
    await freshStorage(page);
    await page.goto("/settings");
    await expect(page.getByRole("main")).toBeVisible();
    await page.keyboard.press("Control+k");
    const input = page.getByRole("dialog", { name: "Command palette" }).getByRole("combobox");
    await expect(input).toBeFocused();
    await page.keyboard.type("NGC 7000 ?");
    await expect(input).toHaveValue("NGC 7000 ?");
    await expect(page.locator("html")).toHaveAttribute("data-theme", "graphite");
    await expect(page).toHaveURL(/\/settings$/);
    await expect(page.getByRole("dialog", { name: "Keyboard shortcuts" })).toHaveCount(0);
  });

  test("? opens the shortcut help; the character-key setting turns single keys off", async ({ page }) => {
    await freshStorage(page);
    await page.goto("/settings");
    await expect(page.getByRole("main")).toBeVisible();
    await page.keyboard.press("?");
    const help = page.getByRole("dialog", { name: "Keyboard shortcuts" });
    await expect(help).toBeVisible();
    await expect(help).toContainText("Command palette");
    await page.keyboard.press("Escape");
    await expect(help).toBeHidden();

    await page.getByRole("switch", { name: "Character-key shortcuts" }).click();
    await page.locator("body").click({ position: { x: 5, y: 300 } });
    await page.keyboard.press("Shift+N");
    await page.keyboard.press("g");
    await page.keyboard.press("o");
    await expect(page.locator("html")).toHaveAttribute("data-theme", "graphite");
    await expect(page).toHaveURL(/\/settings$/);
    // Modifier chords stay.
    await page.keyboard.press("Control+k");
    await expect(page.getByRole("dialog", { name: "Command palette" })).toBeVisible();
  });
});

test.describe("routes (plan 5.2)", () => {
  test("/ goes to /overview on a fresh device, then to the last workspace", async ({ page }) => {
    await freshStorage(page);
    await page.goto("/");
    await expect(page).toHaveURL(/\/overview$/);
    await expect(page.locator('[data-slot="overview"]')).toBeVisible();
    await page.goto("/equipment");
    await expect(page.getByRole("link", { name: "Equipment journal" })).toBeVisible();
    await page.goto("/");
    await expect(page).toHaveURL(/\/equipment$/);
  });

  test("/dashboard goes to /overview, /run to /observe; unknown paths show Not found", async ({ page }) => {
    await freshStorage(page);
    await page.goto("/dashboard");
    await expect(page).toHaveURL(/\/overview$/);
    await expect(page.locator('[data-slot="overview"]')).toBeVisible();
    await page.goto("/run");
    await expect(page).toHaveURL(/\/observe$/);
    await page.goto("/no-such-page");
    await expect(page.locator('[data-page="not-found"]')).toContainText("/no-such-page");
  });

  test("/legacy is retired and the replacement workspaces are reachable in Night", async ({ page }) => {
    await freshStorage(page, { theme: "night", dayTheme: "graphite", nightCalibrated: true });
    await page.goto("/legacy");
    const notFound = page.locator('[data-page="not-found"]');
    await expect(notFound).toContainText("/legacy");
    await notFound.getByRole("link", { name: "Diagnostics" }).click();
    await expect(page.locator('[data-slot="diagnostics"]')).toBeVisible();
    await expect(page.locator("html")).toHaveAttribute("data-theme", "night");
  });

  test("Library shows the capture fallback when the daemon archive is unavailable", async ({ page }) => {
    await freshStorage(page);
    await page.goto("/library");
    await expect(page.getByText("Planned — Library: sessions and frames. Requires the daemon to serve sessions and frames (backend ask 8).")).toBeVisible();
    await expect(page.locator('[data-slot="library-frame-table"]')).toHaveCount(0);
  });
});

test.describe("link and Stop", () => {
  test("offline: the link chip says Not connected and Stop is disabled with its reason", async ({ page }) => {
    await freshStorage(page);
    await page.goto("/observe");
    await expect(page.locator('[data-slot="link-chip"]')).toContainText("Not connected");
    const stop = page.locator('[data-slot="stop-motion"]');
    await expect(stop).toBeDisabled();
    await expect(stop).toHaveAccessibleName("Stop motion (mount, focuser, autofocus)");
    await expect(page.locator('[data-slot="stop-motion-reason"]')).toHaveText("No motion devices connected");
    // Ctrl/Cmd+. sends nothing and says why.
    await page.keyboard.press("Control+.");
    await expect(page.locator('[data-live="polite"]')).toHaveText("No motion devices connected");
    await expect(page.locator('[data-banner="stop"]')).toHaveCount(0);
  });

  test("with a mount connected, Ctrl/Cmd+. sends mount.abort and latches the Stop banner", async ({ page }) => {
    await freshStorage(page);
    const sent: string[] = [];
    await relay(page, MOUNT_CONNECTED, sent);
    await page.goto("/observe");
    await expect(page.locator('[data-slot="link-chip"]')).toContainText("Link live");
    const stop = page.locator('[data-slot="stop-motion"]');
    await expect(stop).toBeEnabled();
    await page.keyboard.press("Control+.");
    const banner = page.locator('[data-banner="stop"]');
    await expect(banner).toContainText(/Stop sent \d\d:\d\d:\d\d · mount: accepted\. Motion resumes only on a new command\./);
    await expect(banner).toContainText("not an e-stop");
    expect(sent).toContain("mount.abort");
    // Over the relay the daemon's HTTP API is not reachable: no focus/abort.
    expect(sent).not.toContain("focus.abort");
    await banner.getByRole("button", { name: "Acknowledge" }).click();
    await expect(banner).toHaveCount(0);
  });

  test("the skip link focuses the workspace", async ({ page }) => {
    await freshStorage(page);
    await page.goto("/settings");
    await expect(page.getByRole("main")).toBeVisible();
    await page.keyboard.press("Tab");
    const skip = page.getByRole("link", { name: "Skip to workspace" });
    await expect(skip).toBeFocused();
    await page.keyboard.press("Enter");
    await expect(page.locator("main#workspace")).toBeFocused();
  });
});
