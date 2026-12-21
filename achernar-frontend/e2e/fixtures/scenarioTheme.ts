import { expect, test as base, type TestInfo } from "@playwright/test";

export function scenarioTheme(testInfo: TestInfo) {
  const theme = testInfo.project.metadata.scenarioTheme;
  return theme === "graphite" || theme === "daylight" || theme === "night" ? theme : null;
}

/** Assert the actual rendered theme in the scenario projects. Ordinary E2E runs are unchanged. */
export const test = base.extend({
  page: async ({ page }, run, testInfo) => {
    await run(page);
    const theme = scenarioTheme(testInfo);
    if (theme && testInfo.status === "passed") {
      await expect(page.locator("html"), `Scenario remained in ${theme} on ${page.url()}`).toHaveAttribute("data-theme", theme);
    }
  },
});
