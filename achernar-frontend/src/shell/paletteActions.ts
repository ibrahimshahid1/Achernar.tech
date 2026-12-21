/*
 * The shell's navigation, theme and view actions in the ActionRegistry
 * (plan 5.6), and how each runs and whether it is available now.
 *
 * The registry's M3 shape has no `run` or `availability`, so the shell keeps
 * them here, keyed by id. Hardware actions stay the registry's; the palette
 * lists Stop motion and the separate emergency stop dialog.
 */

import { actionRegistry, type ActionDef, type NavigationActionDef } from "@/lib/commands/registry";
import type { ThemePref } from "@/lib/theme/prefs";
import { WORKSPACES, SETTINGS_ENTRY } from "./workspaces";

export type Availability = { state: "enabled" } | { state: "disabled"; reason: string } | { state: "hidden" };

const nav = (id: string, label: string, extra: Partial<NavigationActionDef> = {}): NavigationActionDef => ({
  id, label, group: "Navigate", kind: "navigation", risk: "none", ...extra,
});
const ui = (id: string, label: string, group: NavigationActionDef["group"], extra: Partial<NavigationActionDef> = {}): NavigationActionDef => ({
  id, label, group, kind: "ui", risk: "none", ...extra,
});

/** Where each navigation action goes. */
export const NAV_TARGETS: Readonly<Record<string, string>> = {
  ...Object.fromEntries(WORKSPACES.map((ws) => [`nav.${ws.id}`, ws.path])),
  "nav.observe.focus": "/observe/focus",
  "nav.settings": SETTINGS_ENTRY.path,
  "nav.intelligence.cloud": "/intelligence/cloud",
  "nav.diagnostics.activity": "/diagnostics/activity",
};

export const SHELL_ACTIONS: readonly NavigationActionDef[] = [
  ...WORKSPACES.map((ws) => nav(`nav.${ws.id}`, ws.planned ? `Go to ${ws.label} (Planned)` : `Go to ${ws.label}`, {
    aliases: [ws.label.toLowerCase(), ...(ws.id === "equipment" ? ["connect devices", "add device"] : []), ...(ws.subtitle ? [ws.subtitle.toLowerCase()] : [])],
    shortcut: `G ${ws.chord}`,
  })),
  nav("nav.observe.focus", "Go to Observe › Focus", { aliases: ["focus", "loupe"] }),
  nav("nav.settings", "Open Settings", { aliases: ["settings", "preferences"] }),
  nav("nav.intelligence.cloud", "Open cloud validation", { aliases: ["cloud", "COC"] }),
  nav("nav.diagnostics.activity", "Open activity and equipment journal", { aliases: ["command results", "events"] }),
  ui("theme.night.enter", "Enter Night", "Theme", { aliases: ["red", "dark adaptation"], shortcut: "Shift+N" }),
  ui("theme.night.leave", "Leave Night", "Theme"),
  ui("theme.graphite", "Use Graphite theme", "Theme", { aliases: ["graphite", "dark"] }),
  ui("theme.daylight", "Use Daylight theme", "Theme", { aliases: ["daylight", "light"] }),
  ui("theme.system", "Use System theme", "Theme", { aliases: ["system", "auto"] }),
  ui("theme.night.reset-dimmer", "Reset Night dimmer", "Theme", { aliases: ["dimmer", "brightness", "40%"] }),
  ui("ui.alerts", "Open Alert Center", "System", { aliases: ["alerts", "alarms"] }),
  ui("ui.shortcuts", "Keyboard shortcuts", "System", { aliases: ["help", "keys"], shortcut: "?" }),
  ui("ui.sidebar", "Toggle sidebar", "View", { shortcut: "Mod+B" }),
];

/** Adds the shell's actions to the app registry once (idempotent: HMR and tests import twice). */
export function registerShellActions(): void {
  for (const def of SHELL_ACTIONS) if (!actionRegistry.has(def.id)) actionRegistry.register(def);
}

export const THEME_ACTION: Readonly<Record<string, ThemePref>> = {
  "theme.graphite": "graphite",
  "theme.daylight": "daylight",
  "theme.system": "system",
};

export interface PaletteContext {
  pathname: string;
  theme: ThemePref;
  largeNav: boolean;
  stop: { enabled: boolean; reason: string | null };
}

/** Why an action is off right now; disabled ones stay listed with the reason (plan 5.6). */
export function paletteAvailability(def: ActionDef, ctx: PaletteContext): Availability {
  switch (def.id) {
    case "theme.night.enter":
      return ctx.theme === "night" ? { state: "disabled", reason: "Night is on" } : { state: "enabled" };
    case "theme.night.leave":
      return ctx.theme === "night" ? { state: "enabled" } : { state: "disabled", reason: "Night is off" };
    case "theme.graphite":
    case "theme.daylight":
    case "theme.system":
      return ctx.theme === THEME_ACTION[def.id] ? { state: "disabled", reason: "Already in use" } : { state: "enabled" };
    case "ui.sidebar":
      return ctx.largeNav ? { state: "enabled" } : { state: "disabled", reason: "The sidebar is shown in windows 1200 px and wider" };
    case "motion.stop":
      return ctx.stop.enabled ? { state: "enabled" } : { state: "disabled", reason: ctx.stop.reason ?? "Unavailable" };
    default:
      return { state: "enabled" };
  }
}

/** The ids the palette lists, in group order. */
export const PALETTE_GROUP_ORDER = ["Navigate", "Theme", "View", "System", "Equipment"] as const;

export function paletteActions(): ActionDef[] {
  registerShellActions();
  const shell = new Set(SHELL_ACTIONS.map((def) => def.id));
  return actionRegistry.list().filter((def) => shell.has(def.id) || def.id === "motion.stop" || def.id === "equipment.estop");
}

