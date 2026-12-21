import { defineConfig } from "@playwright/test";
import chromium from "./playwright.config";

const port = 4189;
const root = "node_modules/.cache/achernar-scenarios";
const baseURL = `http://127.0.0.1:${port}`;

/** Run the redesign §9.2 fixture cases using the normal no-flash theme bootstrap. */
export default defineConfig({
  ...chromium,
  grep: /\bS(?:1[0-6]|[1-9])\b/,
  outputDir: `${root}/test-results`,
  reporter: [["list"], ["json", { outputFile: `${root}/report.json` }]],
  projects: ["graphite", "daylight", "night"].map((theme) => ({
    name: theme,
    metadata: { scenarioTheme: theme },
    // S8 specifies Night pixels. The all-workspace purity gate also runs independently.
    grepInvert: theme === "night" ? undefined : /\bS8\b/,
    use: {
      baseURL,
      storageState: {
        cookies: [],
        origins: [{
          origin: baseURL,
          localStorage: [{
            name: "achernar.prefs.v1",
            value: JSON.stringify({ theme, nightCalibrated: true }),
          }],
        }],
      },
    },
  })),
  webServer: {
    ...chromium.webServer,
    command: `pnpm exec vite build --outDir ${root}/dist --emptyOutDir && pnpm exec vite preview ${root} --host 127.0.0.1 --port ${port} --strictPort`,
    url: `${baseURL}/__lab`,
  },
});
