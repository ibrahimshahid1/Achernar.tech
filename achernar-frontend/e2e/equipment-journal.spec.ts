import { expect, test, type Page, type Route } from "@playwright/test";
import { idleScenario, installScenario } from "./fixtures/scenarios";

interface JournalEvent {
  seq: number;
  event_id: string;
  at_utc?: string;
  kind?: string;
  device_kind?: string | null;
  payload?: Record<string, unknown>;
}

function event(seq: number, kind = "weather_sample", device: JournalEvent["device_kind"] = "weather"): JournalEvent {
  return { seq, event_id: `original-${seq}`, at_utc: "2026-12-21T16:00:00Z", kind, device_kind: device };
}

async function mockJournal(page: Page, read: () => JournalEvent[]) {
  const requests: number[] = [];
  async function send(route: Route, since: number, limit: number, relay = false) {
    requests.push(since);
    const events = read()
      .filter((item) => item.seq > since)
      .slice(0, limit);
    const payload = { events, next_seq: events.at(-1)?.seq ?? since };
    await route.fulfill({ json: relay ? { type: "COMMAND_RESULT", ok: true, payload } : payload });
  }

  await page.route(/^http:\/\/127\.0\.0\.1:9\/api\/v1\/equipment\/events(?:\?|$)/, async (route) => {
    const params = new URL(route.request().url()).searchParams;
    await send(route, Number(params.get("since_seq") ?? 0), Number(params.get("limit") ?? 500));
  });
  await page.route("http://127.0.0.1:9/api/equipment/command/", async (route) => {
    const command = route.request().postDataJSON() as {
      action?: string;
      payload?: { since_seq?: number; limit?: number };
    } | null;
    if (command?.action !== "equipment.events") return route.fallback();
    await send(route, command.payload?.since_seq ?? 0, command.payload?.limit ?? 500, true);
  });
  return requests;
}

test("rig journal drains the daemon cursor, shows sparse rows, and filters device and event", async ({ page }) => {
  await installScenario(page, idleScenario());
  const events = Array.from({ length: 500 }, (_, n) => event(n + 1));
  events.push(
    { ...event(501, "resume_block_created", null), payload: { reason: "Weather unsafe" } },
    { seq: 502, event_id: "sparse", kind: "device_seen", device_kind: "filterWheel" },
    event(503, "tracking_started", "mount"),
  );
  const requests = await mockJournal(page, () => events);
  await page.goto("/diagnostics/activity");
  const journal = page.getByRole("region", { name: "Equipment journal", exact: true });
  const entries = journal.getByRole("list", { name: "Journal events, newest first" });
  await expect(entries.getByRole("listitem")).toHaveCount(200);
  await expect(entries.getByRole("listitem").first()).toContainText("#503");
  await expect(entries.getByRole("listitem").last()).toContainText("#304");
  expect(requests.slice(0, 2)).toEqual([0, 500]);

  await journal.getByRole("combobox", { name: "Journal device" }).click();
  await page.getByRole("option", { name: "Rig", exact: true }).click();
  await expect(entries.getByRole("listitem")).toHaveCount(1);
  await expect(entries).toContainText("resume block created");
  await entries.getByText("Details", { exact: true }).click();
  await expect(entries).toContainText("Weather unsafe");

  await journal.getByRole("combobox", { name: "Journal device" }).click();
  await page.getByRole("option", { name: "Filter wheel", exact: true }).click();
  await expect(entries).toContainText("device seen");
  await expect(entries.locator("time")).toHaveCount(0);

  await journal.getByRole("combobox", { name: "Journal event type" }).click();
  await page.getByRole("option", { name: "tracking started", exact: true }).click();
  await expect(journal).toContainText("No events match these filters.");
});

test("manual refresh handles restarted sequence numbering and holds safely across link loss", async ({ page }) => {
  const scenario = idleScenario();
  const fixture = await installScenario(page, scenario);
  let events = [event(18, "device_registered", "mount"), event(19, "tracking_started", "mount")];
  const requests = await mockJournal(page, () => events);
  await page.goto("/diagnostics/activity");
  const journal = page.getByRole("region", { name: "Equipment journal", exact: true });
  await expect(journal).toContainText("tracking started");

  events = [{ ...event(1, "daemon_started", null), event_id: "restart-1" }];
  await journal.getByRole("button", { name: "Refresh journal" }).click();
  await expect(journal).toContainText("daemon started");
  await expect(journal).not.toContainText("tracking started");
  expect(requests).toContain(18);
  expect(requests.filter((cursor) => cursor === 0).length).toBeGreaterThanOrEqual(2);

  fixture.set({ ...scenario, status: "fail" });
  await expect(journal).toContainText("Journal refresh needs a live daemon link.");
  await expect(journal.getByRole("button", { name: "Refresh journal" })).toBeDisabled();
  await expect(journal).toContainText("daemon started");
});
