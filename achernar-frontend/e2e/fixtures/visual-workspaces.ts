import { expect, type Page } from "@playwright/test";
import type { SamplesResponse } from "../../src/features/coc-labeling/api";
import { UNKNOWN } from "../../src/features/coc-labeling/layers";
import { encodeGrayPng } from "../../src/features/coc-labeling/png";
import { FRAME_JPEG, loadRecording, type Reply, type Scenario } from "./scenarios";

// The Lab deliberately places all three theme examples on one page and is
// opt-in at build time. /label/coc is shipped, including its separate canvas.
export const workspaceRoutes = [
  { name: "Overview", path: "/overview", ready: '[data-slot="overview"]' },
  { name: "Observe Camera", path: "/observe?panel=camera", ready: '[data-slot="camera-tab"]' },
  { name: "Observe Capture", path: "/observe?panel=capture", ready: '[data-slot="capture-tab"]' },
  { name: "Observe Display", path: "/observe?panel=display", ready: '[data-slot="display-tab"]' },
  { name: "Observe Quality", path: "/observe?panel=quality", ready: '[data-slot="quality-tab"]' },
  { name: "Observe Focus", path: "/observe/focus?panel=focus", ready: '[data-slot="focus-tab"]' },
  { name: "Equipment", path: "/equipment", ready: '[data-slot="equipment"]' },
  ...["camera", "mount", "focuser", "filter-wheel", "guider", "weather", "safety-monitor"].map((kind) => ({
    name: `Equipment ${kind}`,
    path: `/equipment/${kind}`,
    ready: '[data-slot="equipment"]',
  })),
  { name: "Intelligence", path: "/intelligence", ready: '[data-slot="intelligence"]' },
  { name: "Cloud validation", path: "/intelligence/cloud", ready: '[aria-label="Cloud model local validation"]' },
  { name: "Diagnostics", path: "/diagnostics", ready: '[data-slot="diagnostics"]' },
  { name: "Diagnostics activity", path: "/diagnostics/activity", ready: '[aria-label="Journal device"]' },
  { name: "Settings", path: "/settings", ready: '[data-slot="page-scroll"]' },
  { name: "Plan Tonight", path: "/plan", ready: '[data-slot="tonight-chart"]' },
  { name: "Library notice", path: "/library", ready: '[data-workspace="library"][data-library-state="unavailable"]' },
  { name: "COC labeler", path: "/label/coc", ready: 'canvas[aria-label="Native image with your label overlay"]' },
  { name: "Not found", path: "/no-such-workspace", ready: 'main a[href="/overview"]' },
];

export async function visualObservingSite(page: Page) {
  await page.clock.setFixedTime(new Date("2026-12-21T23:30:00Z"));
  await page.addInitScript(() => {
    localStorage.setItem("achernar.observing-site.v1", JSON.stringify({ latitude: 36.073, longitude: -79.792, elevation: 250 }));
  });
}

export async function visualTonightTarget(page: Page) {
  await page.getByRole("combobox", { name: "Catalogue target" }).click();
  await page.getByRole("option", { name: /Andromeda Galaxy/ }).click();
  await expect(page.locator('[data-slot="tonight-chart"] [data-curve="target"]')).toBeAttached();
  await page.locator('[data-slot="plan"] [data-slot="page-scroll"]').evaluate((node) => node.scrollTo(0, 0));
}

export function equipmentFixture(): Scenario {
  const responses = loadRecording("omnisim-phd2-mock").responses as Record<string, Reply>;
  return {
    name: "All seven recorded equipment kinds",
    derived: [],
    status: responses.status.body as Record<string, unknown>,
    replies: {
      commands: responses.commands,
      "camera.descriptor": responses.camera,
      "drivers.capabilities": responses.drivers,
      "mount.descriptor": responses.mount,
      "safety.status": responses.safety,
      "equipment.events": responses.events,
    },
  };
}

export async function mockLabeler(page: Page) {
  const width = 960,
    height = 640;
  const listing: SamplesResponse = {
    packet: { root: "fixture-review", schema_version: "fixture", record_count: 1, ontology: {} },
    counts: { remaining: 1 },
    samples: [
      {
        sample_id: "review-fixture",
        filename: "review-fixture.jpg",
        width,
        height,
        lens_model: null,
        focal_length_mm: null,
        exposure_seconds: null,
        iso: null,
        state: "remaining",
        sealed_files_intact: null,
        review: { approved: false, disposition: null, reviewed_by: null, reason: null },
        progress: { labelled_pixels: 0, region_pixels: 0 },
      },
    ],
  };
  const mask = Buffer.from(await encodeGrayPng(width, height, new Uint8Array(width * height).fill(UNKNOWN)));
  const region = Buffer.from(await encodeGrayPng(width, height, new Uint8Array(width * height)));
  await page.route(/\/api\/samples(?:\/|$)/, async (route) => {
    const path = new URL(route.request().url()).pathname.match(/\/api\/samples.*$/)?.[0];
    if (path === "/api/samples") return route.fulfill({ json: listing });
    if (path === "/api/samples/review-fixture/image")
      return route.fulfill({ body: FRAME_JPEG, contentType: "image/jpeg" });
    if (path === "/api/samples/review-fixture/mask") return route.fulfill({ body: mask, contentType: "image/png" });
    if (path === "/api/samples/review-fixture/region") return route.fulfill({ body: region, contentType: "image/png" });
    return route.abort("blockedbyclient");
  });
}
