/*
 * The global header (plan 5.4): 44 px, 52 px on touch, on `bg` with a
 * hairline below. Left to right: sidebar toggle (Large only) or the menu
 * button (compact height), mark and wordmark, rig chip, workspace title and
 * mode, the activity sentence, the link chip, the alert bell, the palette
 * button, the Night toggle, the theme and dimmer menu, and Stop motion.
 *
 * No control-interlock chip: the relay interlock arrives in M7.
 *
 * Phones (under 600 px) keep the rig chip (compact), the link glyph,
 * Night, Stop (only when a motion device is connected) and an overflow menu.
 *
 * It renders outside every error boundary (D22), so Stop survives any
 * workspace crash.
 */

import { Command, EllipsisVertical, Keyboard, Menu, PanelLeft, Search, Settings } from "lucide-react";
import { useLocation, useNavigate } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Kbd } from "@/components/ui/kbd";
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { unacknowledgedCount } from "@/lib/alerts";
import { useWindowClass } from "@/lib/layout/useWindowClass";
import { ariaKeyShortcuts, formatShortcut } from "@/lib/keyboard/shortcuts";
import { usePrefs, type ThemePref } from "@/lib/theme/prefs";
import { cn } from "@/lib/utils";
import { ActivitySentence } from "./ActivitySentence";
import { AlertBell } from "./AlertCenter";
import { Brand } from "./Brand";
import { LinkChip } from "./LinkChip";
import { toggleNavigation } from "./navModel";
import { NightToggle } from "./NightToggle";
import { RigChip } from "./RigChip";
import { resetNightDimmer, useShellUi } from "./shellUi";
import { StopMotionButton } from "./StopMotionButton";
import { useStopDecision } from "./stop";
import { THEME_LABEL, chooseTheme } from "./themeActions";
import { ThemeMenu } from "./ThemeMenu";
import { useAlertState } from "./useAlertState";
import { workspaceTitle } from "./workspaces";

const HEADER = "box-content flex h-11 shrink-0 items-center gap-1.5 border-b border-border bg-background pointer-coarse:h-13";

function WorkspaceTitle({ className }: { className?: string }) {
  const { pathname } = useLocation();
  const { title, mode } = workspaceTitle(pathname);
  return (
    <h1 data-slot="workspace-title" className={cn("min-w-0 shrink-0 truncate text-lg font-semibold text-fg", className)}>
      {title}
      {mode ? <span className="font-normal text-fg-secondary">{` › ${mode}`}</span> : null}
    </h1>
  );
}

function PaletteButton({ className }: { className?: string }) {
  return (
    <Button
      type="button"
      variant="ghost"
      data-slot="palette-button"
      // The name carries the visible shortcut (WCAG 2.5.3, label in name).
      aria-label={`Command palette ${formatShortcut("Mod+K")}`}
      aria-keyshortcuts={ariaKeyShortcuts("Mod+K")}
      onClick={() => useShellUi.getState().open("palette")}
      className={cn("h-(--control-h) gap-1 px-1.5", className)}
    >
      <Search aria-hidden="true" />
      <Kbd className="hidden lg:inline-flex">{formatShortcut("Mod+K")}</Kbd>
    </Button>
  );
}

function SidebarToggle() {
  const collapsed = usePrefs((s) => s.sidebarCollapsed);
  return (
    <Button
      type="button"
      variant="ghost"
      size="icon"
      data-slot="sidebar-toggle"
      aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
      aria-expanded={!collapsed}
      aria-keyshortcuts={ariaKeyShortcuts("Mod+B")}
      onClick={toggleNavigation}
    >
      <PanelLeft aria-hidden="true" />
    </Button>
  );
}

function NavMenuButton() {
  return (
    <Button
      type="button"
      variant="ghost"
      size="icon"
      data-slot="nav-menu-button"
      aria-label="Navigation"
      aria-haspopup="dialog"
      onClick={() => useShellUi.getState().open("nav")}
    >
      <Menu aria-hidden="true" />
    </Button>
  );
}

const THEMES: readonly ThemePref[] = ["graphite", "daylight", "system", "night"];

/** The phone header's overflow menu: palette, alerts, theme, Settings, shortcuts. */
function OverflowMenu() {
  const navigate = useNavigate();
  const theme = usePrefs((s) => s.theme);
  const { state, now } = useAlertState();
  const count = unacknowledgedCount(state, now);
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button type="button" variant="ghost" size="icon" aria-label="More actions" data-slot="overflow-menu">
          <EllipsisVertical aria-hidden="true" />
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" className="w-60">
        <DropdownMenuItem onSelect={() => useShellUi.getState().open("palette")}>
          <Command aria-hidden="true" />
          Command palette
        </DropdownMenuItem>
        <DropdownMenuItem onSelect={() => useShellUi.getState().open("alerts")}>
          {count === 0 ? "Alerts" : `Alerts (${count} not acknowledged)`}
        </DropdownMenuItem>
        <DropdownMenuSeparator />
        <DropdownMenuLabel>Theme</DropdownMenuLabel>
        <DropdownMenuRadioGroup value={theme} onValueChange={(value) => chooseTheme(value as ThemePref)}>
          {THEMES.map((t) => (
            <DropdownMenuRadioItem key={t} value={t}>{THEME_LABEL[t]}</DropdownMenuRadioItem>
          ))}
        </DropdownMenuRadioGroup>
        <DropdownMenuItem onSelect={resetNightDimmer}>Reset Night dimmer</DropdownMenuItem>
        <DropdownMenuSeparator />
        <DropdownMenuItem onSelect={() => navigate("/settings")}>
          <Settings aria-hidden="true" />
          Settings
        </DropdownMenuItem>
        <DropdownMenuItem onSelect={() => useShellUi.getState().open("help")}>
          <Keyboard aria-hidden="true" />
          Keyboard shortcuts
        </DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  );
}

function PhoneHeader({ compactHeight }: { compactHeight: boolean }) {
  const stop = useStopDecision();
  return (
    <header data-slot="shell-header" data-variant="phone" className={cn(HEADER, "gap-1 px-1 pt-[env(safe-area-inset-top)]")}>
      {compactHeight ? <NavMenuButton /> : null}
      <RigChip compact className="min-w-0 shrink" />
      <LinkChip compact />
      <span className="min-w-0 flex-1" />
      <NightToggle labelClassName="sr-only" className="px-1" />
      {stop.enabled ? <StopMotionButton showReason={false} /> : null}
      <OverflowMenu />
    </header>
  );
}

export function Header() {
  const windowClass = useWindowClass();
  if (windowClass.width === "compact") return <PhoneHeader compactHeight={windowClass.compactHeight} />;
  const large = windowClass.width === "large" && !windowClass.compactHeight;
  return (
    <header data-slot="shell-header" data-variant="full" className={cn(HEADER, "px-1.5 pt-[env(safe-area-inset-top)]")}>
      {large ? <SidebarToggle /> : null}
      {windowClass.compactHeight ? <NavMenuButton /> : null}
      <Brand wordmarkClassName="hidden md:inline" />
      <RigChip className="hidden max-w-64 shrink md:inline-flex" />
      <RigChip compact className="shrink md:hidden" />
      <WorkspaceTitle className="ms-1 hidden md:block" />
      <ActivitySentence className="mx-3 hidden flex-1 md:block" />
      <span className="min-w-0 flex-1 md:hidden" />
      <div className="flex shrink-0 items-center gap-0.5">
        <LinkChip />
        <AlertBell />
        <PaletteButton />
        <NightToggle labelClassName="hidden lg:inline" />
        <ThemeMenu />
        <StopMotionButton className="ms-1" />
      </div>
    </header>
  );
}
