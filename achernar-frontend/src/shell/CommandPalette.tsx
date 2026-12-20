/*
 * The command palette (plan 5.6): Ctrl/Cmd+K or the header button. cmdk in
 * a Radix Dialog (components/ui/command). Navigation targets, theme actions
 * and Stop motion; disabled actions are listed with their reason.
 */

import { defaultFilter } from "cmdk";
import { useLocation, useNavigate } from "react-router-dom";
import {
  Command,
  CommandDialog,
  CommandEmpty,
  CommandGroup,
  CommandInput,
  CommandItem,
  CommandList,
  CommandShortcut,
} from "@/components/ui/command";
import type { ActionDef } from "@/lib/commands/registry";
import { useWindowClass } from "@/lib/layout/useWindowClass";
import { formatShortcut } from "@/lib/keyboard/shortcuts";
import { usePrefs } from "@/lib/theme/prefs";
import {
  NAV_TARGETS,
  PALETTE_GROUP_ORDER,
  THEME_ACTION,
  paletteActions,
  paletteAvailability,
  type Availability,
} from "./paletteActions";
import { toggleNavigation } from "./navModel";
import { announce, leaveNightNow, resetNightDimmer, useOverlay, useShellUi } from "./shellUi";
import { sendStopMotion, useStopDecision } from "./stop";
import { chooseTheme } from "./themeActions";

interface Row {
  def: ActionDef;
  availability: Availability;
}

export function CommandPalette() {
  const overlay = useOverlay("palette");
  const navigate = useNavigate();
  const { pathname } = useLocation();
  const theme = usePrefs((s) => s.theme);
  const windowClass = useWindowClass();
  const stop = useStopDecision();

  const ctx = { pathname, theme, largeNav: windowClass.width === "large" && !windowClass.compactHeight, stop };
  const rows: Row[] = overlay.open
    ? paletteActions()
      .map((def) => ({ def, availability: paletteAvailability(def, ctx) }))
      .filter((row) => row.availability.state !== "hidden")
    : [];

  const run = (def: ActionDef) => {
    useShellUi.getState().close("palette");
    const target = NAV_TARGETS[def.id];
    if (target) {
      navigate(target);
      return;
    }
    const themeChoice = THEME_ACTION[def.id];
    if (themeChoice) {
      chooseTheme(themeChoice);
      return;
    }
    switch (def.id) {
      case "theme.night.enter":
        usePrefs.getState().enterNight();
        announce("Night on");
        break;
      case "theme.night.leave":
        leaveNightNow();
        break;
      case "theme.night.reset-dimmer":
        resetNightDimmer();
        break;
      case "ui.alerts":
        useShellUi.getState().open("alerts");
        break;
      case "ui.shortcuts":
        useShellUi.getState().open("help");
        break;
      case "ui.sidebar":
        toggleNavigation();
        break;
      case "equipment.estop":
        useShellUi.getState().open("estop");
        break;
      case "motion.stop":
        sendStopMotion();
        break;
    }
  };

  return (
    <CommandDialog
      open={overlay.open}
      onOpenChange={overlay.onOpenChange}
      title="Command palette"
      description="Search for a place to go or an action to run."
      className="sm:max-w-lg"
    >
      <Command loop data-slot="command-palette" filter={(value, search, keywords) =>
        /^(?:e-?stop|emergency stop)$/i.test(search.trim())
          ? Number(keywords?.includes("equipment.estop") === true)
          : defaultFilter(value, search, keywords)
      }>
        <CommandInput placeholder="Go to, theme, stop…" autoComplete="off" aria-label="Search actions" />
        <CommandList className="max-h-[min(24rem,60dvh)]">
          <CommandEmpty>No matching action.</CommandEmpty>
          {PALETTE_GROUP_ORDER.map((group) => {
            const groupRows = rows.filter((row) => row.def.group === group);
            if (groupRows.length === 0) return null;
            return (
              <CommandGroup key={group} heading={group}>
                {groupRows.map(({ def, availability }) => {
                  const disabled = availability.state === "disabled";
                  return (
                    <CommandItem
                      key={def.id}
                      value={def.label}
                      keywords={[def.id, ...(def.aliases ?? [])]}
                      disabled={disabled}
                      onSelect={() => run(def)}
                      data-action={def.id}
                    >
                      <span className="flex min-w-0 flex-col">
                        <span>{def.label}</span>
                        {availability.state === "disabled" ? (
                          <span className="text-xs text-fg-tertiary">{availability.reason}</span>
                        ) : null}
                      </span>
                      {def.shortcut ? <CommandShortcut>{formatShortcut(def.shortcut.replace("Ctrl/Cmd", "Mod"))}</CommandShortcut> : null}
                    </CommandItem>
                  );
                })}
              </CommandGroup>
            );
          })}
        </CommandList>
        <p className="border-t border-border px-2.5 py-1 text-xs text-fg-tertiary">Enter runs the selected action. Esc closes.</p>
      </Command>
    </CommandDialog>
  );
}
