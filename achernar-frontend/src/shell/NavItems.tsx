/*
 * Navigation by device class (plan 5.3):
 *
 * - Large (1200 px and up): the shadcn Sidebar, 224 px, collapsible to its
 *   icon rail (Ctrl/Cmd+B). Groups: Operate (Overview, Observe, Plan),
 *   Data (Library), System (Equipment, Intelligence, Diagnostics), and the
 *   footer (Settings, Collapse).
 * - Medium and Expanded (600 to 1199 px): a 56 px rail, icon plus 11 px label.
 * - Compact (under 600 px): the bottom nav with a More sheet.
 * - Compact height (under 480 px tall): no nav; a menu button opens it in a Sheet.
 *
 * The active item is a surface-2 fill with a 2 px start bar in `link`.
 * Planned entries use the circle-dashed glyph, fg-tertiary text and a
 * "Planned" tag; they are links to their notice, never disabled controls.
 */

import { Bell, CircleDashed, Ellipsis, PanelLeftClose, PanelLeftOpen } from "lucide-react";
import { NavLink, useLocation } from "react-router-dom";
import { FOCUS_RING } from "@/components/instrument/tones";
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from "@/components/ui/sheet";
import {
  Sidebar,
  SidebarContent,
  SidebarFooter,
  SidebarGroup,
  SidebarGroupContent,
  SidebarGroupLabel,
  SidebarMenu,
  SidebarMenuButton,
  SidebarMenuItem,
} from "@/components/ui/sidebar";
import { unacknowledgedCount } from "@/lib/alerts";
import { ariaKeyShortcuts } from "@/lib/keyboard/shortcuts";
import { usePrefs } from "@/lib/theme/prefs";
import { cn } from "@/lib/utils";
import { isActivePath, navLabel, toggleNavigation } from "./navModel";
import { useOverlay, useShellUi } from "./shellUi";
import { useAlertState } from "./useAlertState";
import { NAV_GROUPS, SETTINGS_ENTRY, WORKSPACES, workspaceById, type WorkspaceDef } from "./workspaces";

function PlannedTag({ className }: { className?: string }) {
  return (
    <span className={cn("ms-auto shrink-0 rounded-sm border border-border-strong px-1 text-xs leading-4 text-fg-tertiary", className)}>
      Planned
    </span>
  );
}

function WorkspaceIcon({ ws, size = 16 }: { ws: WorkspaceDef; size?: number }) {
  const Icon = ws.planned ? CircleDashed : ws.icon;
  return <Icon aria-hidden="true" size={size} className={cn("shrink-0", ws.planned && "text-fg-tertiary")} />;
}

// ── Large: the shadcn Sidebar ────────────────────────────────────────────

export function ShellSidebar() {
  const { pathname } = useLocation();
  const collapsed = usePrefs((s) => s.sidebarCollapsed);
  return (
    <Sidebar
      collapsible="icon"
      data-shell-nav="sidebar"
      // Below the full-width header (44 px, 52 on touch) and above the status bar (24 px, 32 on touch).
      className="top-11! bottom-6! h-auto! pointer-coarse:top-13! pointer-coarse:bottom-8!"
    >
      <SidebarContent>
        <nav aria-label="Workspaces" className="flex flex-col">
          {NAV_GROUPS.map((group) => (
            <SidebarGroup key={group}>
              <SidebarGroupLabel>{group}</SidebarGroupLabel>
              <SidebarGroupContent>
                <SidebarMenu>
                  {WORKSPACES.filter((ws) => ws.group === group).map((ws) => (
                    <SidebarMenuItem key={ws.id}>
                      <SidebarMenuButton asChild isActive={isActivePath(pathname, ws.path)} tooltip={navLabel(ws)}>
                        <NavLink to={ws.path} data-planned={ws.planned || undefined}>
                          <WorkspaceIcon ws={ws} />
                          <span className={cn(ws.planned && "text-fg-tertiary")}>{ws.label}</span>
                          {ws.planned ? <PlannedTag /> : null}
                        </NavLink>
                      </SidebarMenuButton>
                    </SidebarMenuItem>
                  ))}
                </SidebarMenu>
              </SidebarGroupContent>
            </SidebarGroup>
          ))}
        </nav>
      </SidebarContent>
      <SidebarFooter>
        <SidebarMenu>
          <SidebarMenuItem>
            <SidebarMenuButton asChild isActive={isActivePath(pathname, SETTINGS_ENTRY.path)} tooltip={SETTINGS_ENTRY.label}>
              <NavLink to={SETTINGS_ENTRY.path}>
                <SETTINGS_ENTRY.icon aria-hidden="true" />
                <span>{SETTINGS_ENTRY.label}</span>
              </NavLink>
            </SidebarMenuButton>
          </SidebarMenuItem>
          <SidebarMenuItem>
            <SidebarMenuButton
              type="button"
              onClick={toggleNavigation}
              aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
              aria-keyshortcuts={ariaKeyShortcuts("Mod+B")}
              aria-expanded={!collapsed}
              tooltip={collapsed ? "Expand sidebar" : "Collapse sidebar"}
            >
              {collapsed ? <PanelLeftOpen aria-hidden="true" /> : <PanelLeftClose aria-hidden="true" />}
              <span>Collapse</span>
            </SidebarMenuButton>
          </SidebarMenuItem>
        </SidebarMenu>
      </SidebarFooter>
    </Sidebar>
  );
}

// ── Medium and Expanded: the 56 px rail ──────────────────────────────────

const RAIL_ITEM = cn(
  "relative flex min-h-14 w-full flex-col items-center justify-center gap-0.5 rounded-sm px-0.5 py-1 text-center text-xs leading-3.5 text-fg-secondary",
  "hover:bg-surface-2 hover:text-fg aria-[current=page]:bg-surface-2 aria-[current=page]:font-medium aria-[current=page]:text-fg",
  "before:absolute before:inset-y-1 before:start-0 before:w-0.5 aria-[current=page]:before:bg-link",
  FOCUS_RING,
);

export function Rail() {
  return (
    <nav aria-label="Workspaces" data-shell-nav="rail" className="flex w-14 shrink-0 flex-col gap-0.5 overflow-y-auto border-r border-border bg-background py-0.5">
      {WORKSPACES.map((ws) => (
        <NavLink key={ws.id} to={ws.path} className={RAIL_ITEM} data-planned={ws.planned || undefined}>
          <WorkspaceIcon ws={ws} />
          <span className={cn("max-w-full hyphens-manual", ws.planned && "text-fg-tertiary")}>{ws.railLabel}</span>
          {ws.planned ? <span className="sr-only"> (Planned)</span> : null}
        </NavLink>
      ))}
      <NavLink to={SETTINGS_ENTRY.path} className={cn(RAIL_ITEM, "mt-auto")}>
        <SETTINGS_ENTRY.icon aria-hidden="true" size={16} />
        <span>{SETTINGS_ENTRY.label}</span>
      </NavLink>
    </nav>
  );
}

// ── Compact: the bottom nav and its More sheet ───────────────────────────

const BOTTOM_ITEM = cn(
  "relative flex min-h-14 min-w-0 flex-1 flex-col items-center justify-center gap-0.5 px-0.5 text-xs text-fg-secondary",
  "hover:text-fg aria-[current=page]:bg-surface-2 aria-[current=page]:font-medium aria-[current=page]:text-fg",
  "before:absolute before:inset-x-2 before:top-0 before:h-0.5 aria-[current=page]:before:bg-link",
  FOCUS_RING,
);

const BOTTOM_TABS = ["overview", "observe", "equipment"] as const;
const MORE_ITEMS = ["intelligence", "diagnostics"] as const;
const MORE_PLANNED = ["plan", "library"] as const;

export function BottomNav() {
  const { state, now } = useAlertState();
  const count = unacknowledgedCount(state, now);
  const { pathname } = useLocation();
  const moreActive = [...MORE_ITEMS, ...MORE_PLANNED].some((id) => isActivePath(pathname, workspaceById(id).path))
    || isActivePath(pathname, SETTINGS_ENTRY.path);
  return (
    <nav aria-label="Workspaces" data-shell-nav="bottom" className="flex shrink-0 border-t border-border bg-background pb-[env(safe-area-inset-bottom)]">
      {BOTTOM_TABS.map((id) => {
        const ws = workspaceById(id);
        return (
          <NavLink key={id} to={ws.path} className={BOTTOM_ITEM}>
            <WorkspaceIcon ws={ws} size={18} />
            <span className="max-w-full truncate">{ws.label}</span>
          </NavLink>
        );
      })}
      <button
        type="button"
        className={BOTTOM_ITEM}
        aria-label={count === 0 ? "Alerts, none" : `Alerts, ${count} not acknowledged`}
        onClick={() => useShellUi.getState().open("alerts")}
      >
        <Bell aria-hidden="true" size={18} />
        <span className="inline-flex items-center gap-1">
          <span>Alerts</span>
          {count > 0 ? <span className="font-mono text-fg">{count}</span> : null}
        </span>
      </button>
      <button
        type="button"
        className={cn(BOTTOM_ITEM, moreActive && "bg-surface-2 text-fg before:bg-link")}
        aria-haspopup="dialog"
        onClick={() => useShellUi.getState().open("more")}
      >
        <Ellipsis aria-hidden="true" size={18} />
        <span>More</span>
      </button>
    </nav>
  );
}

const SHEET_ROW = cn(
  "relative flex min-h-(--hit-min) items-center gap-2 rounded-sm px-3 py-2 text-base text-fg hover:bg-surface-2",
  "aria-[current=page]:bg-surface-2 aria-[current=page]:font-medium before:absolute before:inset-y-1 before:start-0 before:w-0.5 aria-[current=page]:before:bg-link",
  FOCUS_RING,
);

function SheetRow({ ws }: { ws: WorkspaceDef }) {
  return (
    <NavLink to={ws.path} className={SHEET_ROW} data-planned={ws.planned || undefined}>
      <WorkspaceIcon ws={ws} />
      <span className={cn("min-w-0 flex-1", ws.planned && "text-fg-tertiary")}>{ws.label}</span>
      {ws.planned ? <PlannedTag /> : null}
    </NavLink>
  );
}

function SettingsRow() {
  return (
    <NavLink to={SETTINGS_ENTRY.path} className={SHEET_ROW}>
      <SETTINGS_ENTRY.icon aria-hidden="true" size={16} />
      <span>{SETTINGS_ENTRY.label}</span>
    </NavLink>
  );
}

export function MoreSheet() {
  const overlay = useOverlay("more");
  return (
    <Sheet open={overlay.open} onOpenChange={overlay.onOpenChange}>
      <SheetContent side="bottom" className="gap-0 pb-[env(safe-area-inset-bottom)]" data-slot="more-sheet">
        <SheetHeader className="border-b border-border px-3 py-2 pr-12">
          <SheetTitle className="text-lg">More</SheetTitle>
          <SheetDescription className="sr-only">Other workspaces and Settings</SheetDescription>
        </SheetHeader>
        <nav aria-label="More workspaces" className="flex flex-col gap-0.5 p-1">
          {MORE_ITEMS.map((id) => <SheetRow key={id} ws={workspaceById(id)} />)}
          <SettingsRow />
          {MORE_PLANNED.map((id) => <SheetRow key={id} ws={workspaceById(id)} />)}
        </nav>
      </SheetContent>
    </Sheet>
  );
}

// ── Compact height: navigation in a Sheet ────────────────────────────────

export function NavSheet() {
  const overlay = useOverlay("nav");
  return (
    <Sheet open={overlay.open} onOpenChange={overlay.onOpenChange}>
      <SheetContent side="left" className="w-72 gap-0" data-slot="nav-sheet">
        <SheetHeader className="border-b border-border px-3 py-2 pr-12">
          <SheetTitle className="text-lg">Navigate</SheetTitle>
          <SheetDescription className="sr-only">Workspaces and Settings</SheetDescription>
        </SheetHeader>
        <nav aria-label="Workspaces" data-shell-nav="sheet" className="flex min-h-0 flex-1 flex-col gap-2 overflow-y-auto p-1">
          {NAV_GROUPS.map((group) => (
            <section key={group} aria-label={group} className="flex flex-col gap-0.5">
              <h3 className="px-3 pt-1 text-micro uppercase text-fg-tertiary">{group}</h3>
              {WORKSPACES.filter((ws) => ws.group === group).map((ws) => <SheetRow key={ws.id} ws={ws} />)}
            </section>
          ))}
          <SettingsRow />
        </nav>
      </SheetContent>
    </Sheet>
  );
}
