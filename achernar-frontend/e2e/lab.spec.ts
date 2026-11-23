import { expect, test, type Page } from "@playwright/test";

// M2 acceptance (redesign plan 9.1): /__lab renders in all three themes, and
// every primitive that takes keyboard focus shows a 2 px solid outline in that
// theme's ring colour (plan 3.12, focus edits; 9.4).

const THEMES = ["graphite", "night", "daylight"] as const;

interface FocusSample {
  column: string | null;
  tag: string;
  role: string | null;
  label: string;
  style: string;
  width: string;
  color: string;
  ring: string;
}

/**
 * Sample the focused element. Each element is tagged once, so a second visit
 * means Tab has wrapped around. The ring colour is resolved through a probe
 * inside the same theme column, because the build may minify #FF0000 to "red".
 */
async function sampleFocus(page: Page): Promise<(FocusSample & { revisit: boolean }) | null> {
  return page.evaluate(() => {
    const el = document.activeElement as HTMLElement | null;
    if (!el || el === document.body) return null;
    const revisit = el.dataset.labVisited === "1";
    el.dataset.labVisited = "1";
    const column = el.closest<HTMLElement>("[data-lab-column]");
    const host = column ?? document.body;
    const probe = document.createElement("span");
    probe.style.color = "var(--ac-ring)";
    host.appendChild(probe);
    const ring = getComputedStyle(probe).color;
    probe.remove();
    const cs = getComputedStyle(el);
    return {
      revisit,
      column: column?.dataset.labColumn ?? null,
      tag: el.tagName.toLowerCase(),
      role: el.getAttribute("role"),
      label: (el.getAttribute("aria-label") || el.textContent || el.getAttribute("placeholder") || "").trim().slice(0, 40),
      style: cs.outlineStyle,
      width: cs.outlineWidth,
      color: cs.outlineColor,
      ring,
    };
  });
}

test("the lab renders every theme column without page errors", async ({ page }) => {
  const errors: string[] = [];
  // The boundary fixtures throw "Fixture: ..." on purpose to show their fallback,
  // and React logs those; anything else is a real error.
  const intentional = (text: string) => text.includes("Fixture: ");
  page.on("pageerror", (e) => { if (!intentional(e.message)) errors.push(e.message); });
  page.on("console", (m) => { if (m.type() === "error" && !intentional(m.text())) errors.push(m.text()); });
  await page.goto("/__lab");
  for (const theme of THEMES) {
    const column = page.locator(`[data-lab-column="${theme}"]`);
    await expect(column).toBeVisible();
    await expect(column.locator("[data-lab-section]")).not.toHaveCount(0);
  }
  expect(errors).toEqual([]);
});

test("every keyboard-focused primitive shows a 2 px solid ring outline", async ({ page }) => {
  await page.goto("/__lab");
  await expect(page.locator('[data-lab-column="daylight"]')).toBeVisible();

  const seen: FocusSample[] = [];
  const failures: string[] = [];
  for (let i = 0; i < 1500; i++) {
    await page.keyboard.press("Tab");
    const s = await sampleFocus(page);
    if (!s) continue;
    if (s.revisit) break; // wrapped around the page
    if (!s.column) continue; // the lab's own header controls
    seen.push(s);
    const ok = s.style === "solid" && s.width === "2px" && s.color === s.ring;
    if (!ok) failures.push(`${s.column}: <${s.tag} role=${s.role}> "${s.label}" → ${s.style} ${s.width} ${s.color} (ring ${s.ring})`);
  }

  const counts = THEMES.map((theme) => `${theme} ${seen.filter((s) => s.column === theme).length}`).join(", ");
  console.log(`focused elements checked: ${counts}`);
  for (const theme of THEMES) {
    expect(seen.filter((s) => s.column === theme).length, `focusable elements reached in ${theme}`).toBeGreaterThan(20);
  }
  expect(failures, failures.join("\n")).toEqual([]);
});
