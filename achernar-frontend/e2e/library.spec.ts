import { expect, test, type Page } from "@playwright/test";
import { seedNight } from "./fixtures/night";
import { channelMax } from "./fixtures/png";
import { FRAME_JPEG } from "./fixtures/scenarios";

const CAPABILITIES = {
  schema_version: 1,
  read_only: true,
  sessions: true,
  frames: true,
  assets: true,
  thumbnails: true,
  review_persistence: false,
  session_lifecycle: false,
};

const SESSION = {
  id: "session-1",
  name: "M31 test session",
  target_name: "M31",
  started_at: "2026-12-20T02:00:00Z",
  ended_at: null,
  status: "recorded",
  frame_count: 1,
};

const frame = (id: string, captured_at: string, assigned = false) => ({
  id,
  capture_id: `capture-${id}`,
  session_id: assigned ? SESSION.id : null,
  session_available: assigned,
  camera_name: "Fixture Archive Camera",
  capture_type: "light",
  captured_at,
  width: 960,
  height: 640,
  exposure_s: 0.032,
  hfr: 2.13,
  fwhm: null,
  star_count: 35,
  thumbnail_available: true,
  // Historical path/URL properties, if a daemon sends them, must remain inert.
  relative_path: "/private/fixture/path.fits",
  preview_url: "https://untrusted.invalid/frame.jpg",
});

const FRAMES = [
  frame("frame-a", "2026-12-20T02:13:05Z", true),
  frame("frame-b", "2026-12-20T02:12:04Z"),
];

async function archiveFixture(page: Page, fault?: { route: "sessions" | "frames"; malformed?: boolean }) {
  const seen = new Set<string>();
  await page.route("**/api/v1/library/**", (route) => {
    const url = new URL(route.request().url());
    const path = url.pathname.split("/library/")[1];
    const headers = { "access-control-allow-origin": "*" };
    seen.add(path);
    if (path === fault?.route) {
      return fault.malformed
        ? route.fulfill({ json: { items: [{ id: "invalid", thumbnail_available: true }], next_cursor: null }, headers })
        : route.fulfill({ status: 404, json: { error: "Fixture route unavailable" }, headers });
    }
    if (path === "capabilities") return route.fulfill({ json: CAPABILITIES, headers });
    if (path === "sessions") return route.fulfill({ json: { items: [SESSION], next_cursor: null }, headers });
    if (path === "frames") {
      const scope = url.searchParams.get("scope");
      const items = scope === "session"
        ? FRAMES.filter((row) => row.session_id === url.searchParams.get("session_id"))
        : scope === "unassigned" ? FRAMES.filter((row) => !row.session_available) : FRAMES;
      return route.fulfill({ json: { items, next_cursor: null }, headers });
    }
    if (path.endsWith("/thumbnail")) {
      return route.fulfill({ body: FRAME_JPEG, contentType: "image/jpeg", headers });
    }
    if (path.endsWith("/assets")) {
      return route.fulfill({
        headers,
        json: {
          next_cursor: null,
          items: [{
            id: "asset-1", role: "sensor_fits", variant: 0, media_type: "application/fits",
            byte_length: 42_000, width: 960, height: 640, bit_depth: 16,
            created_at: FRAMES[0].captured_at, relative_path: "/private/fixture/path.fits",
          }],
        },
      });
    }
    return route.abort();
  });
  return seen;
}

for (const route of ["sessions", "frames"] as const) {
  for (const malformed of [false, true]) {
    test(`Library stays unavailable when only ${route} ${malformed ? "has an invalid response" : "fails"}`, async ({ page }) => {
      const seen = await archiveFixture(page, { route, malformed });
      await page.goto("/library");
      await expect(page.locator('[data-library-state="unavailable"]')).toBeVisible();
      await expect(page.getByText("Planned — Library: sessions and frames.", { exact: false })).toBeVisible();
      const fallback = page.locator('[data-workspace="library"]');
      await expect(fallback.getByRole("link", { name: "Observe › Capture" })).toHaveAttribute("href", "/observe?panel=capture");
      await expect(fallback.getByRole("link", { name: "Overview" })).toHaveAttribute("href", "/overview");
      await expect(page.getByRole("table", { name: "Archive frames" })).toHaveCount(0);
      await expect.poll(() => seen.has("sessions") && seen.has("frames")).toBe(true);
    });
  }
}

test("a pinned relay rig never probes the host archive", async ({ page }) => {
  await page.addInitScript(() => {
    sessionStorage.setItem("achernar.relay-rig", "bc944717-824e-496f-8d71-b272ebc87f4d");
  });
  const seen = await archiveFixture(page);
  await page.goto("/library");
  await expect(page.locator('[data-library-state="unavailable"]')).toBeVisible();
  expect(seen.size).toBe(0);
});

test("Library settles into its fallback when a cached page starts offline", async ({ page }) => {
  await page.addInitScript(() => Object.defineProperty(navigator, "onLine", { value: false }));
  await page.route("**/api/v1/library/**", (route) => route.abort("internetdisconnected"));
  await page.goto("/overview");
  const library = page.locator('a[href="/library"]').first();
  await expect(library).toBeVisible();
  await page.evaluate(() => window.dispatchEvent(new Event("offline")));
  await library.click();
  await expect(page.locator('[data-library-state="unavailable"]')).toBeVisible();
  await expect(page.getByText("The direct archive could not be reached.")).toBeVisible();
});

test("a virtual frame page reaches its last row by keyboard and loads an opaque cursor", async ({ page }) => {
  await archiveFixture(page);
  const rows = Array.from({ length: 55 }, (_, index) => (
    frame(`frame-${index}`, new Date(Date.UTC(2026, 11, 20, 2, 0, 55 - index)).toISOString())
  ));
  const cursors: Array<string | null> = [];
  await page.route("**/api/v1/library/frames?**", (route) => {
    const cursor = new URL(route.request().url()).searchParams.get("cursor");
    cursors.push(cursor);
    return route.fulfill({
      headers: { "access-control-allow-origin": "*" },
      json: { items: cursor === null ? rows.slice(0, 50) : rows.slice(50), next_cursor: cursor === null ? "opaque-next" : null },
    });
  });
  await page.goto("/library");
  const table = page.getByRole("table", { name: "Archive frames" });
  const scroller = page.getByRole("region", { name: "Scrollable frame table" });
  await expect(table).toHaveAttribute("aria-rowcount", "51");
  await expect(table.locator('[aria-rowindex="2"]')).toBeVisible();
  expect(await table.locator("[data-frame-row]").count()).toBeLessThan(50);
  await scroller.focus();
  await page.keyboard.press("End");
  await expect(table.locator('[aria-rowindex="51"] button')).toBeInViewport();
  await page.getByRole("button", { name: "Load more frames" }).click();
  await expect(table).toHaveAttribute("aria-rowcount", "56");
  await scroller.focus();
  await page.keyboard.press("End");
  await expect(table.locator('[aria-rowindex="56"] button')).toBeInViewport();
  expect(cursors).toEqual([null, "opaque-next"]);
});

test("Library scopes real archive rows and compares selected Night JPEGs only while held", async ({ page }) => {
  await seedNight(page, 1);
  const seen = await archiveFixture(page);
  const externalRequests: string[] = [];
  await page.route("https://untrusted.invalid/**", (route) => {
    externalRequests.push(route.request().url());
    return route.abort();
  });
  await page.goto("/library");
  await expect(page.locator('[data-library-state="ready"]')).toBeVisible();
  const table = page.getByRole("table", { name: "Archive frames" });
  await expect(table.getByRole("button")).toHaveCount(2);
  const scope = page.getByRole("combobox", { name: "Frame scope" });
  await scope.click();
  await page.getByRole("option", { name: SESSION.name }).click();
  await expect(table.getByRole("button")).toHaveCount(1);
  await table.getByRole("button").click();
  await expect(page.getByRole("img", { name: "Selected frame thumbnail" })).toBeVisible();
  await expect(page.getByText("sensor fits")).toBeVisible();
  await expect(page.getByText("/private/fixture/path.fits")).toHaveCount(0);
  await page.getByRole("button", { name: "Pin as reference" }).click();

  await scope.click();
  await page.getByRole("option", { name: "Unassigned frames" }).click();
  await expect(table.getByRole("button")).toHaveCount(1);
  await table.getByRole("button").click();
  const hold = page.getByRole("button", { name: "Hold to compare" });
  await expect(hold).toBeEnabled();
  await hold.focus();
  await page.keyboard.down("Space");
  await expect(page.getByRole("img", { name: "Pinned comparison thumbnail" })).toBeVisible();
  expect(channelMax(await page.locator('[data-slot="library-assessment"]').screenshot())).toMatchObject({ g: 0, b: 0 });
  await page.keyboard.up("Space");
  await expect(page.getByRole("img", { name: "Selected frame thumbnail" })).toBeVisible();
  await expect(page.getByRole("img", { name: "Pinned comparison thumbnail" })).toBeHidden();
  expect(seen.has("frames/frame-a/thumbnail") && seen.has("frames/frame-b/thumbnail")).toBe(true);
  expect(externalRequests).toEqual([]);
});
