import { defineConfig } from "@playwright/test";

/*
 * Browser checks on a production build of the dev-only component lab (redesign
 * plan M2 acceptance, D15). The build includes /__lab with VITE_ENABLE_LAB and
 * points every daemon and relay URL at a closed port, so no check can reach
 * real hardware.
 */
const PORT = 4179;
const closed = "http://127.0.0.1:9";

export default defineConfig({
  testDir: "./e2e",
  testIgnore: "visual-daylight.spec.ts",
  fullyParallel: false,
  reporter: [["list"]],
  use: {
    baseURL: `http://127.0.0.1:${PORT}`,
    browserName: "chromium",
    viewport: { width: 1600, height: 1000 },
    // theme.css zeroes transitions under reduced motion, so outlines are never sampled mid-fade.
    reducedMotion: "reduce",
  },
  webServer: {
    command: `pnpm exec vite build && pnpm exec vite preview --host 127.0.0.1 --port ${PORT} --strictPort`,
    url: `http://127.0.0.1:${PORT}/__lab`,
    reuseExistingServer: false,
    timeout: 120_000,
    env: {
      VITE_ENABLE_LAB: "true",
      VITE_DAEMON_URL: `${closed}/api/v1`,
      VITE_DAEMON_WS: "ws://127.0.0.1:9/ws/telemetry",
      VITE_CLOUD_API: `${closed}/api`,
      VITE_CLOUD_WS: "ws://127.0.0.1:9/ws",
    },
  },
});
