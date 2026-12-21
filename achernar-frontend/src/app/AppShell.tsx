/*
 * The application shell (redesign plan 5.3 to 5.7, 6.0, D22).
 *
 * 100dvh; the document never scrolls, panes do. Full-width header on top,
 * then navigation by window class beside the workspace column, then the
 * status bar (840 px and wider, not in compact height). Phones get the
 * bottom nav; compact height gets a menu button and a nav Sheet.
 *
 * The header (with Stop), the banners, the status bar and the live regions
 * render outside every error boundary; each workspace route brings its own
 * WorkspaceBoundary (routes.tsx). Immersive (set by Observe) hides the
 * header, navigation and status bar, and floats Stop at 48 px when a motion
 * device is connected.
 *
 * Landmarks: the skip link "Skip to workspace", header, nav, main, footer.
 */

import { useEffect, type CSSProperties } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { acquireObserveHistory } from "@/features/observe/history/sessionHistory";
import { Outlet, useLocation } from "react-router-dom";
import { FOCUS_RING } from "@/components/instrument/tones";
import { SidebarProvider } from "@/components/ui/sidebar";
import { useShellStore } from "@/lib/layout/shellStore";
import { useWindowClass } from "@/lib/layout/useWindowClass";
import { applyPrefs, pickPrefs, usePrefs } from "@/lib/theme/prefs";
import { cn } from "@/lib/utils";
import { Banners } from "@/shell/Banners";
import { Header, NavMenuButton } from "@/shell/Header";
import { LiveRegions } from "@/shell/LiveRegions";
import { onDemand } from "@/shell/OnDemand";
import { BottomNav, MoreSheet, NavSheet, Rail, ShellSidebar } from "@/shell/NavItems";
import { registerShellActions } from "@/shell/paletteActions";
import { useShellUi } from "@/shell/shellUi";
import { StatusBar } from "@/shell/StatusBar";
import { StopMotionButton } from "@/shell/StopMotionButton";
import { useStopDecision } from "@/shell/stop";
import { useAlertFeed } from "@/shell/useAlertFeed";
import { useGlobalShortcuts } from "@/shell/useGlobalShortcuts";
import { useLinkAnnouncements } from "@/shell/useShellStatus";
import { isWorkspacePath } from "@/shell/workspaces";

const EmergencyDialog = onDemand("estop", () => import("@/features/equipment/EmergencyStop"));
const CommandPalette = onDemand("palette", () => import("@/shell/CommandPalette").then((m) => ({ default: m.CommandPalette })));
const ShortcutHelp = onDemand("help", () => import("@/shell/ShortcutHelp").then((m) => ({ default: m.ShortcutHelp })));
const AlertCenter = onDemand("alerts", () => import("@/shell/AlertCenter").then((m) => ({ default: m.AlertCenter })));

registerShellActions();

/**
 * The collapsed sidebar is 48 px, widened on coarse pointers so its 44 px
 * targets and the group padding fit (the M3 lab finding: at 48 px they overflowed).
 */
const SIDEBAR_VARS = { "--sidebar-width-icon": "max(3rem, calc(var(--hit-min) + 1rem))" } as CSSProperties;

function SkipLink() {
  return (
    <a
      href="#workspace"
      onClick={(event) => {
        event.preventDefault();
        document.getElementById("workspace")?.focus();
      }}
      className={cn(
        "sr-only focus:not-sr-only focus:fixed focus:start-2 focus:top-2 focus:z-50 focus:rounded-sm focus:border focus:border-border-strong focus:bg-popover focus:px-3 focus:py-2 focus:text-base focus:text-fg",
        FOCUS_RING,
      )}
    >
      Skip to workspace
    </a>
  );
}

/** `/` returns to the last workspace on this device (plan 5.2). */
function useLastWorkspace(pathname: string) {
  useEffect(() => {
    if (!isWorkspacePath(pathname)) return;
    if (usePrefs.getState().lastWorkspace !== pathname) usePrefs.getState().set({ lastWorkspace: pathname });
  }, [pathname]);
}

/** `system` follows the OS between Graphite and Daylight while the page is open. */
function useSystemTheme() {
  const theme = usePrefs((s) => s.theme);
  useEffect(() => {
    if (theme !== "system" || typeof window.matchMedia !== "function") return;
    const mql = window.matchMedia("(prefers-color-scheme: light)");
    const apply = () => applyPrefs(pickPrefs(usePrefs.getState()));
    mql.addEventListener("change", apply);
    return () => mql.removeEventListener("change", apply);
  }, [theme]);
}

/** Night suppresses the OS-drawn context menu (plan 3.4, leak closures). */
function useNightContextMenu() {
  useEffect(() => {
    const onContextMenu = (event: MouseEvent) => {
      if (usePrefs.getState().theme === "night") event.preventDefault();
    };
    document.addEventListener("contextmenu", onContextMenu);
    return () => document.removeEventListener("contextmenu", onContextMenu);
  }, []);
}

/**
 * The shell's per-tick work, in a leaf so the 1 s clock re-renders nothing
 * else: the alert feed and the polite link announcements.
 */
function ShellTicker() {
  const client = useQueryClient();
  useEffect(() => acquireObserveHistory(client), [client]);
  useAlertFeed();
  useLinkAnnouncements();
  return null;
}

function FloatingStop() {
  const stop = useStopDecision();
  if (!stop.enabled) return null;
  return (
    <div data-slot="floating-stop" className="fixed end-[max(0.75rem,env(safe-area-inset-right))] top-[max(0.75rem,env(safe-area-inset-top))] z-40">
      <StopMotionButton variant="floating" showReason={false} />
    </div>
  );
}

export default function AppShell() {
  const location = useLocation();
  const windowClass = useWindowClass();
  const immersive = useShellStore((s) => s.immersive);
  const collapsed = usePrefs((s) => s.sidebarCollapsed);

  useGlobalShortcuts();
  useLastWorkspace(location.pathname);
  useSystemTheme();
  useNightContextMenu();

  // Going to another page closes the shell's sheets and dialogs (Observe's ?panel= changes do not).
  useEffect(() => {
    useShellUi.getState().close();
  }, [location.pathname]);

  const { width, compactHeight } = windowClass;
  const showNav = !immersive && !compactHeight;
  const sidebar = showNav && width === "large";
  const rail = showNav && (width === "medium" || width === "expanded");
  const bottomNav = showNav && width === "compact";
  const statusBar = !immersive && !compactHeight && (width === "expanded" || width === "large");

  return (
    <SidebarProvider
      open={!collapsed}
      onOpenChange={(open) => usePrefs.getState().set({ sidebarCollapsed: !open })}
      style={SIDEBAR_VARS}
      data-shell="app"
      data-window-class={width}
      data-compact-height={compactHeight || undefined}
      data-immersive={immersive || undefined}
      className="app-shell h-dvh min-h-0 flex-col overflow-hidden bg-background text-fg"
    >
      <ShellTicker />
      <SkipLink />
      {immersive ? null : <Header />}
      <div className="flex min-h-0 flex-1">
        {sidebar ? <ShellSidebar /> : null}
        {rail ? <Rail /> : null}
        <div data-slot="workspace-column" className="flex min-w-0 flex-1 flex-col">
          <Banners />
          <main id="workspace" tabIndex={-1} data-slot="workspace" className="relative min-h-0 flex-1 overflow-hidden">
            <Outlet />
          </main>
        </div>
      </div>
      {statusBar ? <StatusBar /> : null}
      {bottomNav ? <BottomNav /> : null}
      {immersive ? (
        <>
          <div className="fixed start-[max(0.25rem,env(safe-area-inset-left))] top-[max(0.25rem,env(safe-area-inset-top))] z-40">
            <NavMenuButton />
          </div>
          <FloatingStop />
        </>
      ) : null}
      <LiveRegions />
      <EmergencyDialog />
      <CommandPalette />
      <ShortcutHelp />
      <AlertCenter />
      <NavSheet />
      <MoreSheet />
    </SidebarProvider>
  );
}
