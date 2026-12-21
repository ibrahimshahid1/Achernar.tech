import { defineConfig } from "@playwright/test";
import chromium from "./playwright.config";

const port = 4188;
const previewRoot = "node_modules/.cache/achernar-webkit";
const baseURL = `http://127.0.0.1:${port}`;

// Advisory engine checks on a separate, isolated production build.
export default defineConfig({
  ...chromium,
  testMatch: "platform-night.spec.ts",
  outputDir: "test-results/webkit-advisory",
  use: { ...chromium.use, baseURL, browserName: "webkit" },
  webServer: {
    ...chromium.webServer,
    // Use the build output as the preview root to avoid the dev server API proxy.
    command: `pnpm exec vite build --outDir ${previewRoot}/dist --emptyOutDir && pnpm exec vite preview ${previewRoot} --host 127.0.0.1 --port ${port} --strictPort`,
    url: `${baseURL}/__lab`,
    // The browser intercepts these routes on the isolated preview server.
    env: {
      VITE_ENABLE_LAB: "true",
      VITE_DAEMON_URL: "/api/v1",
      VITE_DAEMON_WS: "/ws/telemetry",
      VITE_CLOUD_API: "/api",
      VITE_CLOUD_WS: "/ws",
    },
  },
});
