import { expect, test, type Page } from "@playwright/test";
import { channelMax } from "./png";

export type NightLevel = 1 | 0.4;

export async function seedNight(page: Page, level: NightLevel) {
  await page.addInitScript((nightLevel) => {
    localStorage.setItem("achernar.prefs.v1", JSON.stringify({ theme: "night", nightLevel, nightCalibrated: true }));
  }, level);
}

/** Use genuine transient activation, including in headless Chromium. */
export async function enterDocumentFullscreen(page: Page) {
  await page.evaluate(() => {
    window.addEventListener(
      "keydown",
      function enter(event) {
        if (!event.isTrusted || event.key !== "F9") return;
        event.preventDefault();
        window.removeEventListener("keydown", enter, true);
        void document.documentElement.requestFullscreen().catch((error: unknown) => {
          document.documentElement.dataset.fullscreenTestError = String(error);
        });
      },
      true,
    );
  });
  await page.keyboard.press("F9");
  await expectDocumentFullscreen(page);
}

export async function expectDocumentFullscreen(page: Page) {
  await expect
    .poll(
      () =>
        page.evaluate(() => {
          return (
            document.documentElement.dataset.fullscreenTestError ??
            (document.fullscreenElement === document.documentElement ? "document" : "not fullscreen")
          );
        }),
      { message: "The actual document must enter fullscreen" },
    )
    .toBe("document");
}

/** Catch authored leakage even if the multiply guard masks it in screenshots. */
export async function auditNightDocument(page: Page) {
  return page.evaluate(() => {
    const properties = [
      "color",
      "background-color",
      "border-top-color",
      "border-right-color",
      "border-bottom-color",
      "border-left-color",
      "outline-color",
      "caret-color",
      "fill",
      "stroke",
    ];
    const media = new Set(["img", "video", "canvas"]);
    const cache = new Map<string, boolean>();
    const pixel = document.createElement("canvas");
    pixel.width = pixel.height = 1;
    const colorContext = pixel.getContext("2d", { willReadFrequently: true });
    if (!colorContext) throw new Error("Night check requires a 2D canvas to resolve CSS colors");
    const context = colorContext;
    function leaks(value: string): boolean {
      const previous = cache.get(value);
      if (previous !== undefined) return previous;
      // Chromium serializes ordinary computed colors as rgb()/rgba(). Check
      // these numerically so a small nonzero color never rounds down to black.
      const rgb =
        /^(?:rgba?\(|color\(srgb\s+)([-.\de+]+)[,\s]+([-.\de+]+)[,\s]+([-.\de+]+)(?:\s*[,/]\s*([-.\de+]+))?\)$/i.exec(
          value,
        );
      let result = false;
      if (rgb) {
        const [, , green, blue, alpha] = rgb;
        result = (alpha === undefined || Number(alpha) !== 0) && (Number(green) !== 0 || Number(blue) !== 0);
      } else if (CSS.supports("color", value)) {
        // CSS Color 4 styles can serialize as oklab(), lab(), etc. Resolve
        // those through Chromium's sRGB canvas, as in composited output.
        context.clearRect(0, 0, 1, 1);
        context.fillStyle = value;
        context.fillRect(0, 0, 1, 1);
        const [, g, b, a] = context.getImageData(0, 0, 1, 1).data;
        result = a > 0 && (g > 0 || b > 0);
      }
      cache.set(value, result);
      return result;
    }

    const violations = new Map<string, { element: string; property: string; value: string; count: number }>();
    function record(element: Element, property: string, value: string, pseudo = "") {
      const selector =
        element.localName +
        (element.id ? `#${element.id}` : "") +
        (element.hasAttribute("data-slot") ? `[data-slot=${element.getAttribute("data-slot")}]` : "") +
        pseudo;
      const key = JSON.stringify([selector, property, value]);
      const entry = violations.get(key);
      if (entry) entry.count++;
      else violations.set(key, { element: selector, property, value, count: 1 });
    }
    const elements = [document.documentElement, ...document.querySelectorAll("body, body *")];
    for (const element of elements) {
      if (element.localName === "select") record(element, "native select", "present");
      if (element.hasAttribute("title")) record(element, "title attribute", element.getAttribute("title") ?? "");
      const style = getComputedStyle(element);
      if (
        media.has(element.localName) &&
        !["shader", "authored"].includes(element.getAttribute("data-night") ?? "") &&
        !/url\(["']?[^)]*#night-luma["']?\)/.test(style.filter)
      ) {
        record(element, "missing Night media treatment", style.filter);
      }
      for (const property of properties) {
        const value = style.getPropertyValue(property);
        if (leaks(value)) record(element, property, value);
      }
      for (const pseudo of ["::before", "::after"]) {
        const style = getComputedStyle(element, pseudo);
        if (style.content === "none" || style.content === "normal") continue;
        for (const property of properties) {
          const value = style.getPropertyValue(property);
          if (leaks(value)) record(element, property, value, pseudo);
        }
      }
    }
    return { checked: elements.length, violations: [...violations.values()] };
  });
}

export async function expectNightSurface(page: Page, label: string, level: NightLevel) {
  await expect(page.locator("html"), label).toHaveAttribute("data-theme", "night");
  expect(await page.locator("html").evaluate((el) => el.style.getPropertyValue("--night-level"))).toBe(String(level));
  const guard = page.locator("#night-guard");
  await expect(guard, `${label} guard`).toBeVisible();
  await expect(guard, `${label} dimmer multiplier`).toHaveCSS(
    "background-color",
    `rgb(${Math.round(level * 255)}, 0, 0)`,
  );
  await page.evaluate(() => document.fonts.ready.then(() => undefined));
  const authored = await auditNightDocument(page);
  expect.soft(authored.violations, `${label}, computed checks over ${authored.checked} elements`).toEqual([]);
  const image = await page.screenshot({ caret: "initial" });
  const { r, g, b, width, height } = channelMax(image);
  if (g !== 0 || b !== 0) await test.info().attach(label, { body: image, contentType: "image/png" });
  expect.soft({ g, b }, `${label}, all ${width}×${height} pixels (max R=${r})`).toEqual({ g: 0, b: 0 });
  expect.soft(r, `${label} renders visible Night content`).toBeGreaterThan(0);
}
