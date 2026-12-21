import { expect, type Page, type Route } from "@playwright/test";
import { test } from "./fixtures/scenarioTheme";
import AxeBuilder from "@axe-core/playwright";
import { idleScenario, r50Scenario, loadRecording, installScenario, type Scenario } from "./fixtures/scenarios";

const equipment = (page: Page) => page.locator('[data-slot="equipment"]');
const button = (page: Page, name: string) => page.getByRole("button", { name, exact: true });
const fact = (page: Page, label: string) =>
  equipment(page).getByText(label, { exact: true }).and(page.locator("dt")).locator("..").locator("dd");
function sim(): Scenario {
  const { responses: r } = loadRecording("omnisim-phd2-mock");
  return {
    name: "Six OmniSim devices and mock PHD2",
    derived: [],
    status: r.status.body as Record<string, unknown>,
    replies: {
      commands: r.commands,
      "camera.descriptor": r.camera,
      "drivers.capabilities": r.drivers,
      "mount.descriptor": r.mount,
      "safety.status": r.safety,
      "equipment.events": r.events,
      "equipment.discover": r.discovery,
    },
  };
}
async function open(p: Page, s: Scenario, path = "") {
  const ctl = await installScenario(p, s);
  await p.goto("/equipment" + path);
  await expect(equipment(p)).toBeVisible();
  return ctl;
}
test("S1 · real R50 recording, one row and one absent line", async ({ page }) => {
  await open(page, r50Scenario());
  const rig = equipment(page);
  await expect(rig.locator("[data-device]")).toHaveCount(1);
  await expect(rig.getByText(/^Not configured:/)).toHaveCount(1);
  await expect(rig.getByText(/^Not configured:/)).toContainText(
    "Mount · Focuser · Filter wheel · Guider · Weather · Safety monitor",
  );
  await expect(rig.getByRole("link", { name: "Observe › Camera" })).toHaveAttribute("href", "/observe?panel=camera");
  await expect(button(page, "Scan for cameras")).toBeDisabled();
});
test("S2 · offline never reports absent equipment", async ({ page }) => {
  await open(page, { ...idleScenario(), status: "fail" });
  await expect(equipment(page)).toContainText("Hardware state unknown");
  await expect(equipment(page)).not.toContainText("Not configured");
  await expect(button(page, "Add device")).toBeDisabled();
});

test("S10 · the equipment camera row marks the simulator", async ({ page }) => {
  await open(page, r50Scenario({ driverId: "sim" }));
  const camera = equipment(page).locator('[data-device="camera"]');
  await expect(camera.getByText("Simulator", { exact: true }).last()).toBeVisible();
});
test("S3 · disabled focuser drivers stay distinct from discovery", async ({ page }) => {
  await open(page, idleScenario(), "/focuser");
  await button(page, "Add Focuser").click();
  await expect(button(page, "MoonLite")).toBeDisabled();
  await expect(button(page, "USB Serial")).toBeDisabled();
  await expect(page.getByRole("dialog")).toContainText("Not compiled in this build");
  await expect(button(page, "Connect")).toHaveCount(0);
});
test("Alpaca selection expires on server edits and uses the reported device option", async ({ page }) => {
  const idle = idleScenario();
  idle.replies["equipment.discover"] = sim().replies["equipment.discover"];
  const ctl = await open(page, idle, "/mount");
  await button(page, "Add Mount").click();
  const url = page.getByLabel("Alpaca server URL");
  await url.fill("http://127.0.0.1:32323");
  await button(page, "Query Alpaca server").click();
  await expect(button(page, "Connect")).toBeVisible();
  await url.fill("http://example.invalid");
  await expect(button(page, "Connect")).toHaveCount(0);
  await url.fill("http://127.0.0.1:32323");
  await button(page, "Query Alpaca server").click();
  await button(page, "Connect").click();
  await expect
    .poll(() => ctl.sent.find((x) => x.action === "equipment.connect")?.payload)
    .toEqual({ equipment_type: "mount", driver: "alpaca", index: 0, option: "http://127.0.0.1:32323#device=0" });
});
for (const [kind, label, action] of [
  ["mount", "Abort mount motion", "mount.abort"],
  ["focuser", "Halt focuser", "focuser.abort"],
  ["filter-wheel", "Abort change", "filter_wheel.abort"],
  ["guider", "Stop guiding", "guider.stop"],
]) {
  test("S6 · stale " + kind + " retains abort", async ({ page }) => {
    const start = new Date("2026-12-20T12:00:00Z");
    await page.clock.install({ time: start });
    const ctl = await installScenario(page, sim());
    const relay = "**/api/equipment/command/";
    let stallStatus = false;
    let releaseStatus = () => {};
    const stalled = new Promise<void>((resolve) => { releaseStatus = resolve; });
    const heldStatusReplies: Promise<void>[] = [];
    const holdStatus = async (route: Route) => {
      const request = route.request();
      if (!stallStatus || request.method() !== "POST" || request.postDataJSON()?.action !== "equipment.status") return route.fallback();
      const reply = stalled.then(() => route.fallback());
      heldStatusReplies.push(reply);
      await reply;
    };
    await page.route(relay, holdStatus);
    try {
      await page.goto("/equipment/" + kind);
      await expect(button(page, label)).toBeEnabled();
      await expect(button(page, "Add device")).toBeEnabled();
      if (kind === "focuser") await expect(fact(page, "Position")).toHaveText("25000");
      // Once the relay is stalled, age the last successful read by six seconds.
      stallStatus = true;
      await expect.poll(() => heldStatusReplies.length).toBeGreaterThan(0);
      await page.clock.fastForward(6000);
      await expect(equipment(page)).toContainText("Status stale", { timeout: 10000 });
      await expect(button(page, label)).toBeEnabled();
      await expect(button(page, "Add device")).toBeDisabled();
      await expect(button(page, "E-stop")).toBeEnabled();
      await expect(equipment(page)).not.toContainText("25000");
      await button(page, label).click();
      await expect.poll(() => ctl.sent.some((x) => x.action === action)).toBe(true);
    } finally {
      await page.unroute(relay, holdStatus);
      releaseStatus();
      await Promise.all(heldStatusReplies);
    }
  });
}
test("S11 · lost moving focuser retains reconnect and announces loss", async ({ page }) => {
  const s = sim();
  if (s.status === "fail") throw Error();
  const data = s.status;
  const health = data.device_health as Record<string, unknown>;
  const ctl = await open(
    page,
    { ...s, status: { ...data, focuser: { ...(data.focuser as object), moving: true } } },
    "/focuser",
  );
  const row = equipment(page).locator('[data-device="focuser"]');
  await expect(row).toContainText("Moving");
  ctl.set({
    ...s,
    status: {
      ...data,
      focuser: null,
      device_health: { ...health, focuser: { connected: false, state: "lost", last_error: "timed out" } },
    },
  });
  await expect(row).toContainText("Lost");
  await expect(page.getByText(/Focuser lost while moving/i).first()).toBeVisible();
  await row.getByRole("button", { name: "Reconnect" }).click();
  await expect(page.getByRole("dialog")).toContainText("Alpaca server URL");
});
for (const response of ["lost reply", "pending"] as const) {
  test(`S13 · a relay ${response} verifies late without repeating connect`, async ({ page }) => {
    const ctl = await open(page, idleScenario());
    let sends = 0;
    await page.route("**/api/equipment/command/", async (route) => {
      const command = route.request().postDataJSON();
      if (command.action !== "equipment.connect") return route.fallback();
      sends++;
      expect(command.wait_seconds).toBe(90);
      return response === "lost reply"
        ? route.fulfill({ status: 503, json: { type: "COMMAND_RESULT", ok: false, error: "Local daemon is not reachable from Django." } })
        : route.fulfill({ status: 202, json: { type: "COMMAND_RESULT", ok: null, pending: true } });
    });
    await button(page, "Add device").click();
    await button(page, "DSLR (gphoto2)").click();
    await button(page, "Connect manually").click();
    const dialog = page.getByRole("dialog");
    await expect(dialog).toContainText(response === "lost reply" ? "The relay lost the reply" : "watching device state");
    await expect(dialog).not.toContainText("Rejected");
    ctl.set(r50Scenario({ streaming: false }));
    await expect(equipment(page)).toContainText("Verified · late");
    expect(sends).toBe(1);
  });
}
test("S16 · uncertain stream has a reconnect action", async ({ page }) => {
  await open(page, r50Scenario({ streaming: false, activity: "error", lastError: "PTP I/O error" }));
  const row = equipment(page).locator('[data-device="camera"]');
  await expect(row).toContainText("Stream state uncertain: reconnect required");
  await expect(row.getByRole("button", { name: "Reconnect" })).toBeVisible();
});
test("Emergency stop palette is distinct from software Stop, Clear requires confirmation", async ({ page }) => {
  const s = sim(),
    ctl = await open(page, s);
  await page.keyboard.press("ControlOrMeta+k");
  await page.getByPlaceholder("Go to, theme, stop…").fill("estop");
  await expect(page.locator("[cmdk-item]")).toHaveCount(1);
  await page.keyboard.press("Enter");
  const dialog = page.getByRole("dialog", { name: "Emergency stop" });
  await dialog.getByRole("checkbox").check();
  await dialog.getByRole("button", { name: "E-stop" }).click();
  await expect
    .poll(() => ctl.sent.find((x) => x.action === "equipment.estop")?.payload)
    .toEqual({ abort_exposure: true });
  await page.keyboard.press("Escape");
  ctl.set({
    ...s,
    status: {
      ...(s.status as object),
      resume_blocks: [{ id: "b1", kind: { kind: "estop" }, reason: "emergency stop" }],
    },
  });
  await button(page, "Clear").click();
  expect(ctl.sent.some((x) => x.action === "equipment.clear_resume_block")).toBe(false);
  await page.getByRole("alertdialog").getByRole("button", { name: "Clear" }).click();
  await expect
    .poll(() => ctl.sent.find((x) => x.action === "equipment.clear_resume_block")?.payload)
    .toEqual({ id: "b1" });
});
test("Seven connected devices, mobile detail navigation and Night keyboard access", async ({ page }) => {
  await open(page, sim());
  await expect(equipment(page).locator("[data-device]")).toHaveCount(7);
  await page.keyboard.press("Shift+n");
  await expect(page.locator("html")).toHaveAttribute("data-theme", "night");
  for (const width of [1440, 1200, 840, 780, 600, 360, 320]) {
    await page.setViewportSize({ width, height: 800 });
    const row = equipment(page).locator('[data-device="mount"] a');
    await row.focus();
    await page.keyboard.press("Enter");
    await expect(equipment(page)).toContainText("RA · J2000");
    expect(await equipment(page).evaluate((el) => el.scrollWidth - el.clientWidth)).toBeLessThanOrEqual(1);
    if (width < 840) {
      await expect(row).toBeHidden();
      await page.getByRole("link", { name: "Rig", exact: true }).click();
    }
  }
});
for (const theme of ["graphite", "daylight"]) {
  test("Equipment accessibility · " + theme, async ({ page }) => {
    await page.addInitScript((t) => localStorage.setItem("achernar.prefs.v1", JSON.stringify({ theme: t })), theme);
    await open(page, sim(), "/mount");
    await expect(button(page, "Slew")).toBeVisible();
    const result = await new AxeBuilder({ page })
      .withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"])
      .analyze();
    expect(result.violations.map((v) => [v.id, v.nodes.map((n) => n.target)])).toEqual([]);
  });
}

test("Mount guards unknown frames, names center exposures and confirms sync", async ({ page }) => {
  const s = sim();
  const ctl = await open(page, s, "/mount");
  await page.getByLabel("RA · J2000", { exact: true }).fill("06:00:00");
  await page.getByLabel("Dec · J2000", { exact: true }).fill("-5");
  await button(page, "Center").click();
  await expect(page.getByRole("alertdialog")).toContainText("three 5 s");
  await button(page, "Cancel").click();
  await button(page, "Sync").click();
  await expect(page.getByRole("alertdialog")).toContainText("J2000");
  await button(page, "Cancel").click();
  expect(ctl.sent.filter((x) => ["mount.center", "mount.sync"].includes(x.action))).toHaveLength(0);
  if (s.status === "fail") throw Error();
  ctl.set({ ...s, status: { ...s.status, mount: { ...(s.status.mount as object), frame: "unknown" } } });
  await expect(button(page, "Slew")).toBeDisabled();
  await expect(button(page, "Sync")).toBeDisabled();
  await expect(button(page, "Abort mount motion")).toBeEnabled();
});

test("Mount shows the selected coordinate format and exposes its driver setup", async ({ page }) => {
  const s = sim();
  if (s.status === "fail") throw Error();
  s.status.mount = { ...(s.status.mount as object), ra: 5.5, dec: 0, ra_j2000: null, dec_j2000: null };
  await page.addInitScript(() => {
    localStorage.setItem("achernar.prefs.v1", JSON.stringify({ coordinateFormat: "decimal" }));
  });
  const ctl = await open(page, s, "/mount");
  await expect(fact(page, "RA · JNow (apparent)")).toHaveText("5.50000 h");
  await expect(fact(page, "Dec · JNow (apparent)")).toHaveText("0.00000°");
  await expect(fact(page, "RA · J2000")).toHaveText("--");
  await expect(fact(page, "Interface")).toHaveText("v4");
  await expect(fact(page, "DeviceState")).toHaveText("yes");
  await expect(equipment(page).getByRole("link", { name: "Driver setup page" })).toHaveAttribute(
    "href",
    "http://127.0.0.1:32323/setup/v1/telescope/0/setup",
  );
  ctl.set({ ...s, status: { ...s.status, mount: { ...(s.status.mount as object), frame: "j2000" } } });
  await expect(fact(page, "RA · J2000")).toHaveText("5.50000 h");
  await expect(fact(page, "Dec · J2000")).toHaveText("0.00000°");
});

test("Guider shows pixel RMS without a scale and reports the last dither result", async ({ page }) => {
  const s = sim();
  if (s.status === "fail") throw Error();
  const guide = {
    ...(s.status.guider as object),
    pixel_scale: null,
    rms_ra_px: 0,
    rms_dec_px: 0.4,
    rms_total_px: 0.4,
    dx: 0,
    dy: -0.5,
    last_dither: { at: "2026-12-20T22:04:00Z", dx: 0, dy: -0.5, settle_status: 1 },
  };
  s.status.guiding = s.status.guider = guide;
  await open(page, s, "/guider");
  await expect(fact(page, "Pixel scale")).toHaveText("--");
  await expect(fact(page, "RMS · RA / Dec / total")).toHaveText("-- / -- / --");
  await expect(fact(page, "RMS · guide pixels")).toHaveText("0.00 / 0.40 / 0.40");
  await expect(fact(page, "Last step · dx / dy")).toHaveText("0.00 px / -0.50 px");
  await expect(fact(page, "Last dither")).toContainText("settle failed (1)");
  await expect(fact(page, "Dither time")).toContainText("22:04:00");
});
test("Wheel owns the guider and focuser until the offset settles", async ({ page }) => {
  const s = sim();
  if (s.status === "fail") throw Error();
  const ctl = await open(
    page,
    { ...s, status: { ...s.status, busy: { ...(s.status.busy as object), filter_changing: true } } },
    "/filter-wheel",
  );
  await expect(fact(page, "Verified slot")).toHaveText("0");
  await expect(button(page, "Re-verify Red")).toBeDisabled();
  await expect(button(page, "Change to Green")).toBeDisabled();
  await expect(button(page, "Abort change")).toBeEnabled();
  await equipment(page).locator("[data-device=guider] a").click();
  await expect(button(page, "Start guiding")).toBeDisabled();
  await expect(button(page, "Stop guiding")).toBeEnabled();
  await equipment(page).locator("[data-device=focuser] a").click();
  await expect(button(page, "+10 steps")).toBeDisabled();
  await expect(button(page, "Halt focuser")).toBeEnabled();
  ctl.set(s);
  await expect(button(page, "+10 steps")).toBeEnabled();
});

test("Safety supervisor remains available with no safety monitor configured", async ({ page }) => {
  const s = idleScenario();
  s.replies["safety.status"] = { status: 200, body: { state: "none", on_unsafe: "park", policy_running: false } };
  const ctl = await open(page, s);
  await equipment(page).getByRole("link", { name: "Safety supervisor" }).click();
  const supervisor = equipment(page).getByRole("heading", { name: "Safety supervisor" }).locator("..");
  await expect(supervisor).toContainText("NO MONITOR");
  await expect(supervisor).toContainText("No safety monitor is connected");
  await expect(fact(page, "Unsafe policy")).toHaveText("park");
  await expect(fact(page, "Policy running")).toHaveText("no");
  expect(ctl.sent.some((x) => x.action === "safety.status")).toBe(true);
});
test("Safety gate and missing sensor data remain explicit", async ({ page }) => {
  const s = sim();
  if (s.status === "fail") throw Error();
  const ctl = await open(page, s, "/safety-monitor");
  const detail = equipment(page).locator("section").first();
  await expect(detail).toContainText("SAFE");
  ctl.set({
    ...s,
    status: {
      ...s.status,
      safety: { state: "unknown" },
      safety_monitor: { ...(s.status.safety_monitor as object), is_safe: null, level: null },
    },
  });
  await expect(detail).toContainText("UNKNOWN");
  ctl.set({
    ...s,
    status: {
      ...s.status,
      safety: { state: "unsafe" },
      safety_monitor: { ...(s.status.safety_monitor as object), is_safe: false, level: "unsafe" },
      weather: { ...(s.status.weather as object), fields: { humidity_pct: { state: "stale", value: 99 } } },
    },
  });
  await expect(detail).toContainText("UNSAFE");
  await equipment(page).locator("[data-device=weather] a").click();
  await expect(detail).toContainText("stale");
  await expect(detail).not.toContainText("99 %");
});
test("Exposure abort targets the active bulb, disconnect requires explicit approval", async ({ page }) => {
  const s = r50Scenario({ streaming: false, activity: "exposing", exposureS: 60 });
  // The original November recording predates IBR-19.
  const descriptor = s.replies["camera.descriptor"];
  if (!descriptor || descriptor === "fail") throw Error();
  const body = descriptor.body as { capabilities: { supports_exposure_abort: boolean } };
  body.capabilities.supports_exposure_abort = true;
  if (s.status === "fail") throw Error();
  const ctl = await open(
    page,
    {
      ...s,
      status: {
        ...s.status,
        camera: {
          ...(s.status.camera as object),
          capture_actions: ["camera.abort_exposure"],
          exposure_abortable: true,
          operation_id: "bulb-test",
        },
      },
    },
    "/camera",
  );
  await button(page, "Disconnect").click();
  await expect(page.getByRole("alertdialog")).toContainText("abandons the exposure");
  await button(page, "Cancel").click();
  expect(ctl.sent.some((x) => x.action === "equipment.disconnect")).toBe(false);
  await button(page, "Abort exposure").click();
  await expect
    .poll(() => ctl.sent.find((x) => x.action === "camera.abort_exposure")?.payload)
    .toEqual({ capture_id: "bulb-test" });
});

test("Filter seed import needs approval and abort remains available during motion", async ({ page }) => {
  const s = sim();
  const ctl = await open(page, s, "/filter-wheel");
  await button(page, "Import TOML seeds").click();
  await expect(page.getByRole("alertdialog")).toContainText("offsets");
  expect(ctl.sent.some((x) => x.action === "filter_wheel.import_seed")).toBe(false);
  await page.getByRole("alertdialog").getByRole("button", { name: "Import TOML seeds" }).click();
  await expect.poll(() => ctl.sent.some((x) => x.action === "filter_wheel.import_seed")).toBe(true);
  if (s.status === "fail") throw Error();
  ctl.set({ ...s, status: { ...s.status, filter_wheel: { ...(s.status.filter_wheel as object), moving: true } } });
  await expect(button(page, "Change to Green")).toBeDisabled();
  await button(page, "Abort change").click();
  await expect.poll(() => ctl.sent.some((x) => x.action === "filter_wheel.abort")).toBe(true);
});

test("PHD2 recalibration is opt-in and invalid dither amounts are blocked", async ({ page }) => {
  const s = sim();
  const ctl = await open(page, s, "/guider");
  const check = page.getByRole("checkbox", { name: "Recalibrate on start" });
  await expect(check).not.toBeChecked();
  await check.check();
  await button(page, "Start guiding").click();
  await expect.poll(() => ctl.sent.find((x) => x.action === "guider.start")?.payload).toEqual({ recalibrate: true });
  if (s.status === "fail") throw Error();
  const guiding = { ...(s.status.guiding as object), state: "guiding", settling: false };
  ctl.set({ ...s, status: { ...s.status, guiding } });
  await expect(button(page, "Dither")).toBeEnabled();
  const amount = page.getByLabel("Dither amount (guide pixels)");
  await amount.fill("-1");
  await expect(button(page, "Dither")).toBeDisabled();
  await amount.fill("3.5");
  await page.getByRole("checkbox", { name: "RA only" }).check();
  await button(page, "Dither").click();
  await expect
    .poll(() => ctl.sent.find((x) => x.action === "guider.dither")?.payload)
    .toEqual({ amount_px: 3.5, ra_only: true });
});
