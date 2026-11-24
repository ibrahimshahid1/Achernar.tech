/*
 * Theme choices from a menu, the palette or Settings (plan 3.13, 3.4).
 *
 * Choosing Graphite, Daylight or System while in Night is an explicit
 * choice, so it leaves Night at once; the second-press rule is for Shift+N
 * and the Night toggle. Night is never entered automatically.
 */

import { usePrefs, type ThemePref } from "@/lib/theme/prefs";
import { announce, useNotices } from "./shellUi";

export const THEME_LABEL: Readonly<Record<ThemePref, string>> = {
  graphite: "Graphite",
  daylight: "Daylight",
  system: "System",
  night: "Night",
};

export const THEME_ORDER: readonly ThemePref[] = ["graphite", "daylight", "system", "night"];

/** Apply a theme choice from a menu, the palette or Settings. */
export function chooseTheme(theme: ThemePref): void {
  const prefs = usePrefs.getState();
  if (theme === prefs.theme) return;
  if (theme === "night") {
    prefs.enterNight();
    announce("Night on");
    return;
  }
  // An explicit choice leaves Night at once (plan 3.4).
  if (prefs.theme === "night") useNotices.getState().dismiss("night-leave");
  prefs.setTheme(theme);
  announce(`${THEME_LABEL[theme]} theme`);
}
