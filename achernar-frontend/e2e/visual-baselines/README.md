# Workspace visual regression

The Linux Chromium snapshots gate the Daylight matrix in CI. The checks use four workspace sizes, fixed-clock recorded rig fixtures, and the Lab component sheets. The additional screenshots cover the Daylight states from the redesign plan and the extra responsive sizes in S9. The existing Night checks cover S8.

From `achernar-frontend`, run the Chromium comparison on Linux with the browser from the pinned Playwright package.

```sh
pnpm exec playwright install --with-deps --only-shell chromium
pnpm exec playwright test --config playwright.visual.config.ts --project chromium
```

For an intentional change, re-run the affected tests with `--update-snapshots=all` using Linux Chromium. Include before-and-after images or the generated Playwright diff in the PR and apply the `visual-baseline` label for reviewer verification. CI compares against the checked-in files and fails when a baseline is missing. The maximum different-pixel ratio is 0.002 for workspaces and 0.001 for the Lab sheets.

To run advisory WebKit comparisons, make a separate local reference with that engine and then run a comparison-only pass using the same directory. Keep those platform-specific images outside the checked-in Linux Chromium baselines.

```sh
pnpm exec playwright install webkit
export ACHERNAR_VISUAL_BASELINES=$(mktemp -d)
pnpm exec playwright test --config playwright.visual.config.ts --project webkit --update-snapshots=all
pnpm exec playwright test --config playwright.visual.config.ts --project webkit
```
