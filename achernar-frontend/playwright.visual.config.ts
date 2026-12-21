import { defineConfig } from "@playwright/test";

const port = 4191;
const baseURL = `http://127.0.0.1:${port}`;
const previewRoot = "node_modules/.cache/achernar-visual";
const baselineRoot = process.env.ACHERNAR_VISUAL_BASELINES ?? "{testDir}/visual-baselines";

export default defineConfig({
  testDir: "./e2e",
  testMatch: "visual-daylight.spec.ts",
  outputDir: "test-results/visual",
  snapshotPathTemplate: `${baselineRoot}/{platform}/{projectName}/{arg}{ext}`,
  // Missing baselines fail. Creating or replacing them is always explicit.
  updateSnapshots: "none",
  reporter: [["list"]],
  fullyParallel: true,
  use: { baseURL, colorScheme: "light", reducedMotion: "reduce", locale: "en-US", timezoneId: "UTC" },
  expect: { toHaveScreenshot: { animations: "disabled", caret: "hide", scale: "css", maxDiffPixelRatio: 0.002 } },
  projects: [
    { name: "chromium", use: { browserName: "chromium" } },
    { name: "webkit", use: { browserName: "webkit" } },
  ],
  webServer: {
    // Preview the isolated static output without the development API proxy.
    command: `pnpm exec vite build --outDir ${previewRoot}/dist --emptyOutDir && pnpm exec vite preview ${previewRoot} --host 127.0.0.1 --port ${port} --strictPort`,
    url: `${baseURL}/__lab`,
    timeout: 120_000,
    env: {
      VITE_ENABLE_LAB: "true",
      VITE_DAEMON_URL: "/api/v1",
      VITE_DAEMON_WS: "/ws/telemetry",
      VITE_CLOUD_API: "/api",
      VITE_CLOUD_WS: "/ws",
    },
  },
});
