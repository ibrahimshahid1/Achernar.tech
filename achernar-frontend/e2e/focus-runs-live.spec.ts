import { readFileSync } from "node:fs";
import { expect, test, type Page, type WebSocketRoute } from "@playwright/test";
import { parseNumberInput } from "../src/lib/format/number";
import { seedNight } from "./fixtures/night";
import { channelMax } from "./fixtures/png";
import { installScenario, r50Scenario, TELEMETRY_WS } from "./fixtures/scenarios";

const DIRECT = "http://127.0.0.1:9/api/v1/focus/";
const RIG = "79a974a0-c78a-4af3-9235-1ec02d57131c";
const RELAY = `ws://127.0.0.1:9/ws/focus/${RIG}/`;
const startedAt = "2026-12-20T20:30:00Z";
const positions = [12300, 12350, 12400, 12450, 12500, 12550, 12600];

// Synthetic OmniSim run responses in the daemon's FocusRunResponse schema.
const sweep = (runId: string, revision: number, state: string, changes = {}) => ({
  run_id: runId,
  revision,
  state,
  started_at: runId ? startedAt : null,
  finished_at: ["Converged", "Failed", "Aborted"].includes(state) ? "2026-12-20T20:32:00Z" : null,
  start_position: runId ? 12450 : null,
  sweep_positions: runId ? positions : [],
  rig_id: "omnisim",
  camera_name: "Simulator",
  camera_driver: "sim",
  filter_name: null,
  filter_verified: false,
  hfr_source: "classical",
  best_position: null,
  best_hfr: null,
  samples_count: 0,
  samples: [],
  rejected_samples: [],
  fit: null,
  failure_reason: null,
  abort_requested: false,
  ...changes,
});
type Snapshot = ReturnType<typeof sweep>;
const sample = (position: number, hfr: number, star_count: number) => ({
  position, hfr, star_count, timestamp: startedAt, frame_id: null,
});
const previous = sweep("previous", 19, "Converged", {
  best_position: 12448,
  best_hfr: 2.2,
  samples_count: positions.length,
  samples: positions.map((position, index) => sample(position, 2.2 + Math.abs(index - 3) * 0.35, 18)),
});
const liveSamples = [sample(12300, 5.4, 5), sample(12350, 4.3, 10), sample(12400, 2.1, 17)];
const updated = (revision: number, changes = {}) => sweep("live", revision, "Measuring", {
  best_position: 12400,
  best_hfr: 2.1,
  samples_count: liveSamples.length,
  samples: liveSamples,
  rejected_samples: [{
    position: 12450, timestamp: startedAt, frame_id: null, hfr: null, star_count: 0, reason: "No measurable stars",
  }],
  ...changes,
});
const event = (type: string, run: Snapshot) => JSON.stringify({ type, run_id: run.run_id, run, new_state: run.state });
const card = (page: Page) => page.locator("[data-slot=focus-run-card]");
const chart = (page: Page) => card(page).locator("[data-slot=focus-v-curve]").first();

type RecordedEvent = {
  run: { fit?: { position_interval?: { level: number; lower: number; upper: number } } | null };
};

function recordedFocusRun() {
  return JSON.parse(
    readFileSync(new URL("./fixtures/recorded/omnisim-focus-run.json", import.meta.url), "utf8"),
  ) as {
    twoPositionsMeasured: RecordedEvent;
    converged: RecordedEvent;
    qualificationRefusal: { status: number; body: { error: { code: string; message: string } } };
  };
}

async function simulator(page: Page) {
  const scenario = r50Scenario({ streaming: false, focuser: true, driverId: "sim" });
  if (scenario.status === "fail") throw new Error("Expected a live fixture");
  scenario.derived.push("Simulated focuser, selected rig identity and M9 autofocus responses.");
  scenario.status = { ...scenario.status, daemon_id: RIG, focuser: { ...scenario.status.focuser as object, driver: "sim" } };
  scenario.replies["POST focus/abort"] = { status: 200, body: {} };
  scenario.replies["GET focus/drift"] = { status: 200, body: { status: "uninitialized" } };
  return installScenario(page, scenario);
}

test("M9 · direct sweep lives across two tabs and reload, aborts without waiting, and keeps history", async ({ page, context }) => {
  let current = sweep("", 0, "Idle");
  const sockets = new Map<Page, WebSocketRoute>();
  const publish = (type: string, run: Snapshot) => {
    current = run;
    for (const socket of sockets.values()) socket.send(event(type, run));
  };

  async function instrument(tab: Page) {
    const control = await simulator(tab);
    await tab.route(DIRECT + "status", (route) => route.fulfill({ json: current }));
    await tab.route(DIRECT + "history", (route) => route.fulfill({
      json: current.state === "Aborted" ? [previous, current] : [previous],
    }));
    await tab.routeWebSocket(TELEMETRY_WS, (socket) => {
      sockets.set(tab, socket);
      const timer = setInterval(() => socket.send(JSON.stringify({ type: "TELEMETRY_UPDATE" })), 250);
      socket.onClose(() => {
        if (sockets.get(tab) === socket) sockets.delete(tab);
        clearInterval(timer);
      });
    });
    return control;
  }

  await instrument(page);
  let complete!: () => void;
  const pendingRun = new Promise<void>((resolve) => { complete = resolve; });
  await page.route(DIRECT + "run", async (route) => {
    publish("FOCUS_RUN_STARTED", sweep("live", 20, "Initializing"));
    await pendingRun;
    await route.fulfill({ json: current });
  });

  try {
    await page.goto("/observe/focus");
    await card(page).getByRole("button", { name: "Start autofocus" }).click();
    await card(page).getByRole("button", { name: "Begin sweep" }).click();
    await expect(card(page).getByText("Initializing", { exact: true })).toBeVisible();
    publish("FOCUS_RUN_STATE_CHANGED", sweep("live", 21, "Moving"));
    await expect(card(page).getByText("Moving", { exact: true })).toBeVisible();
    publish("FOCUS_SAMPLE_CAPTURED", updated(22));
    await expect(chart(page).getByRole("img")).toHaveAttribute("aria-label", /3 measured and 1 rejected/);
    await expect(chart(page).locator("[data-focus-tier=filled]")).toHaveCount(1);
    await expect(chart(page).locator("[data-focus-tier=half]")).toHaveCount(1);
    await expect(chart(page).locator("[data-focus-tier=hollow]")).toHaveCount(1);
    await expect(chart(page).locator("[data-focus-mark=prior]")).toHaveCount(1);
    await expect(card(page)).toContainText("RB-2 acceptance · provisional");

    const other = await context.newPage();
    const control = await instrument(other);
    await other.goto("/observe/focus");
    await expect(chart(other).getByRole("img")).toHaveAttribute("aria-label", /3 measured and 1 rejected/);
    await expect(card(other).getByRole("button", { name: "Start autofocus" })).toBeDisabled();
    await other.reload();
    await expect(chart(other).getByRole("img")).toHaveAttribute("aria-label", /3 measured and 1 rejected/);
    await sockets.get(other)!.close({ code: 1012, reason: "Direct telemetry reconnected" });
    await expect(card(other).getByText("Last received sweep", { exact: true })).toBeVisible();
    await expect(card(other).getByRole("button", { name: "Start autofocus" })).toBeDisabled();
    await expect(card(other).getByRole("button", { name: "Abort autofocus" })).toBeEnabled();
    await expect(card(other).getByText("Measuring", { exact: true })).toBeVisible();

    publish("FOCUS_RUN_STATE_CHANGED", updated(23, { abort_requested: true }));
    await expect(card(other).getByText("Abort requested", { exact: true })).toBeVisible();
    for (const socket of sockets.values()) socket.send(event("FOCUS_RUN_STATE_CHANGED", sweep("old", 3, "Moving")));
    await expect(card(other)).toContainText("Abort requested");
    await card(other).getByRole("button", { name: "Abort autofocus" }).click();
    await expect.poll(() => control.sent.filter((entry) => entry.action === "POST focus/abort")).toHaveLength(1);

    const aborted = updated(24, { state: "Aborted", finished_at: "2026-12-20T20:32:00Z", abort_requested: true });
    publish("FOCUS_RUN_STATE_CHANGED", aborted);
    complete();
    await expect(card(page).locator("[data-slot=focus-run-result]").first()).toContainText("Aborted");
    await expect(card(other)).toContainText("RB-2 acceptance pending · incomplete measured sweep");
    await card(other).getByText("Sweep history · latest 2").click();
    await expect(card(other).getByText("2026-12-20 20:32:00 UTC").first()).toBeVisible();
    await card(other).getByRole("button", { name: "View curve" }).last().click();
    await expect(card(other).locator('[data-focus-mark="best"]')).toHaveCount(2);
  } finally {
    complete();
  }
});

test("M9 · a selected relay rig renders a Night-safe read-only curve and recovers after restart", async ({ page }, info) => {
  await seedNight(page, 0.4);
  await simulator(page);
  await page.addInitScript((rig) => sessionStorage.setItem("achernar.relay-rig", rig), RIG);
  const directCalls: string[] = [];
  const focusSockets: string[] = [];
  const fit = {
    method: "Parabola",
    optimal_position: 12375.5,
    predicted_hfr: 2.1,
    coefficients: [0.0003, 0, 2.1, 12375.5],
    position_interval: { level: 0.95, lower: 12275.25, upper: 12487.75 },
  };
  page.on("request", (request) => {
    if (request.url().startsWith(DIRECT)) directCalls.push(request.url());
  });
  let first: WebSocketRoute | undefined;
  let allowReconnect!: () => void;
  const reconnect = new Promise<void>((resolve) => { allowReconnect = resolve; });
  await page.routeWebSocket("**/ws/focus/**", async (socket) => {
    focusSockets.push(socket.url());
    if (!first) {
      first = socket;
      socket.send(JSON.stringify({
        type: "FOCUS_SNAPSHOT",
        status: updated(25, { fit, best_position: 12376 }),
        history: [previous],
      }));
      return;
    }
    await reconnect;
    socket.send(JSON.stringify({
      type: "FOCUS_SNAPSHOT",
      status: sweep("new-process", 1, "Initializing"),
      history: [],
    }));
  });

  try {
    await page.goto("/observe/focus");
    await expect(card(page)).toContainText("Relay telemetry · read-only");
    await expect(card(page).getByRole("button", { name: "Start autofocus" })).toBeDisabled();
    await expect(card(page).getByRole("button", { name: "Abort autofocus" })).toBeDisabled();
    await expect(chart(page)).toContainText("Parabola fit");
    await expect(chart(page).locator("[data-focus-mark=fit]")).toHaveCount(1);
    await expect(chart(page).locator("[data-focus-mark=rejected]")).toHaveCount(1);
    const interval = chart(page).locator("[data-focus-mark=position-interval]");
    await expect(interval.locator("line").first()).toHaveAttribute("x1", "42");
    // Only the in-range endpoint gets a tick. The label still shows both reported bounds.
    await expect(interval.locator("line")).toHaveCount(2);
    await expect(chart(page).getByRole("img")).toHaveAccessibleDescription(
      /approximate 95% confidence interval · 12\s275\.25 to 12\s487\.75 steps/,
    );
    const channels = channelMax(await chart(page).screenshot({ path: info.outputPath("night-focus-curve.png") }));
    expect(channels.r).toBeGreaterThan(0);
    expect([channels.g, channels.b]).toEqual([0, 0]);

    first!.send(event("FOCUS_RUN_STATE_CHANGED", updated(26, {
      fit: { ...fit, position_interval: { level: 0.95, lower: 12375.4999, upper: 12375.5001 } },
    })));
    const bounds = chart(page).locator("[data-slot=focus-position-interval]");
    await expect(bounds).toContainText(/12\s375\.4999 to 12\s375\.5001 steps/);

    first!.send(event("FOCUS_RUN_STATE_CHANGED", updated(27, {
      fit: { ...fit, optimal_position: 12470, coefficients: [0.0003, 0, 2.1, 12470] },
    })));
    // The model still reaches the active plot, but its optimum is outside this run's measured support.
    await expect(interval).toHaveCount(0);
    await expect(bounds).toHaveCount(0);
    await expect(chart(page).getByRole("img")).not.toHaveAttribute("aria-describedby");
    await expect(chart(page).locator("[data-focus-mark=fit]")).toHaveCount(1);

    await first!.close({ code: 1012, reason: "Relay reconnected" });
    await expect(card(page)).toContainText("Autofocus telemetry is stale");
    await expect(chart(page).getByRole("img")).toHaveAttribute("aria-label", /3 measured and 1 rejected/);
    allowReconnect();
    await expect(card(page).getByText("Initializing", { exact: true })).toBeVisible();
    await expect(card(page).getByText("Autofocus telemetry is stale")).toHaveCount(0);
    expect(focusSockets).toEqual([RELAY, RELAY]);
    expect(directCalls).toEqual([]);
  } finally {
    allowReconnect();
  }
});

test("M9 · the annunciator follows authoritative sweep state and renders the daemon 412 detail", async ({ page }) => {
  const { qualificationRefusal } = recordedFocusRun();
  expect(qualificationRefusal).toMatchObject({
    status: 412,
    body: { error: { code: "focus_unqualified", message: expect.any(String) } },
  });
  let current = updated(23);
  let socket: WebSocketRoute | undefined;
  await simulator(page);
  await page.route(DIRECT + "status", (route) => route.fulfill({ json: current }));
  await page.routeWebSocket(TELEMETRY_WS, (connection) => { socket = connection; });
  await page.goto("/intelligence");
  const focus = page.getByRole("row").filter({ has: page.getByRole("rowheader", { name: "Focus", exact: true }) });
  await expect(focus).toContainText("CLASSICAL AF");
  await expect(focus).toContainText("Measuring");
  current = sweep("live", 24, "Failed", { failure_reason: "No accepted focus fit" });
  socket!.send(event("FOCUS_RUN_FAILED", current));
  await expect(focus).toContainText("MANUAL");
  await page.route(DIRECT + "run", (route) => route.fulfill({
    status: qualificationRefusal.status,
    json: qualificationRefusal.body,
  }));
  await page.goto("/observe/focus");
  await expect(card(page)).toContainText("No accepted focus fit");
  await card(page).getByRole("button", { name: "Start autofocus" }).click();
  await card(page).getByRole("button", { name: "Begin sweep" }).click();
  await expect(card(page).locator('[data-action="focus.run"] [data-slot="command-detail"]')).toHaveJSProperty(
    "textContent", qualificationRefusal.body.error.message,
  );
});

test("M9 · recorded simulator frames stay provisional until the sweep brackets focus", async ({ page }) => {
  const { twoPositionsMeasured, converged } = recordedFocusRun();
  const interval = converged.run.fit?.position_interval;
  if (!interval) throw new Error("Recorded convergence is missing its fitted-position confidence interval");
  expect(interval.level).toBe(0.95);
  let snapshot = twoPositionsMeasured.run;
  let socket: WebSocketRoute | undefined;
  await simulator(page);
  await page.route(DIRECT + "status", (route) => route.fulfill({ json: snapshot }));
  await page.route(DIRECT + "history", (route) => route.fulfill({ json: snapshot === converged.run ? [snapshot] : [] }));
  await page.routeWebSocket(TELEMETRY_WS, (connection) => {
    socket = connection;
    connection.send(JSON.stringify(twoPositionsMeasured));
  });
  await page.goto("/observe/focus");
  const acceptance = card(page).getByRole("region", { name: "RB-2 acceptance" });
  const range = chart(page).locator("[data-focus-mark=position-interval]");
  const bounds = chart(page).locator("[data-slot=focus-position-interval]");
  await expect(chart(page).getByRole("img")).toHaveAttribute("aria-label", /6 measured and 0 rejected/);
  await expect(chart(page).locator("[data-focus-tier]")).toHaveCount(6);
  await expect(range).toHaveCount(0);
  await expect(bounds).toHaveCount(0);
  await expect(acceptance).toContainText("provisional");
  await expect(acceptance.getByText("Not enough samples yet", { exact: true })).toHaveCount(4);
  await expect(card(page).getByRole("button", { name: "Abort autofocus" })).toBeEnabled();
  await expect(card(page).getByRole("button", { name: "Start autofocus" })).toBeDisabled();

  snapshot = converged.run;
  socket!.send(JSON.stringify(converged));
  await expect(chart(page).getByRole("img")).toHaveAttribute("aria-label", /21 measured and 0 rejected/);
  await expect(chart(page).locator("[data-focus-mark=fit]")).toHaveCount(1);
  await expect(range).toHaveCount(1);
  await expect(bounds).toContainText("approximate 95% confidence interval");
  const reportedBounds = (await bounds.innerText()).split(" · ").at(-1)?.replace(/ steps$/, "");
  const [lower = "", upper = ""] = reportedBounds?.split(" to ") ?? [];
  expect(parseNumberInput(lower)).toBeCloseTo(interval.lower, 2);
  expect(parseNumberInput(upper)).toBeCloseTo(interval.upper, 2);
  await expect(chart(page)).toContainText(/Best position · 10\s025 steps/);
  await expect(chart(page)).toContainText("Hyperbola fit · predicted HFR 1.64 px");
  await expect(card(page).locator("[data-slot=focus-run-result]").first()).toContainText("confirmed by a verification frame");
  await expect(acceptance).not.toContainText("provisional");
  await expect(acceptance.getByText("Pass", { exact: true })).toHaveCount(4);
});
