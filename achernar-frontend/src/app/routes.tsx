/*
 * Routes (redesign plan 5.2). The shell's routes render inside AppShell;
 * /label/coc and /__lab stay outside it (App.tsx).
 *
 *   /                      → the last workspace on this device, else /observe (until Overview ships in M6)
 *   /observe, /observe/focus  Observe, Live and Focus modes (?panel= belongs to Observe)
 *   /overview, /equipment[/:kind], /intelligence[/*], /diagnostics[/*]
 *                            not built until M5 to M7: an honest pane with [Open legacy console]
 *   /plan, /library        Planned notices
 *   /settings              Settings
 *   /legacy                the old HardwareConsole inside the shell (Night: a notice)
 *   /dashboard             → /legacy (→ /overview after M6)
 *   /run                   → /observe (RUN_REDIRECT_TARGET)
 *   *                      Not found, with links
 *
 * Each workspace route has its own WorkspaceBoundary (D22): a crash or a
 * pending lazy chunk shows "Loading Observe…" or the error in the workspace
 * area only; the header, Stop, banners and the status bar stay. The boundary
 * is keyed per workspace; Live and Focus share Observe's key and instance.
 */

import { Navigate, type RouteObject } from "react-router-dom";
import { LegacyRoute } from "@/shell/LegacyRoute";
import { EquipmentDevice, HomeRedirect, ObservePage, SettingsPage, WorkspaceRoute } from "@/shell/RouteElements";
import { LibraryPlanned, NotYetMigrated, PlanPlanned } from "@/shell/WorkspacePanes";
import AppShell from "./AppShell";
import NotFound from "./NotFound";

export { DEFAULT_WORKSPACE } from "@/shell/workspaces";

/**
 * Where /run goes: Observe, which replaced the run room's live view. It went
 * to /legacy until Observe passed the live-view parity tests and the R50
 * smoke test on 2026-11-24 (plan 8.1 rule 6).
 */
export const RUN_REDIRECT_TARGET = "/observe";

/** /dashboard → /legacy until M6, then /overview. */
export const DASHBOARD_REDIRECT_TARGET = "/legacy";

// A route table, not a component module: Fast Refresh reloads it whole.
// eslint-disable-next-line react-refresh/only-export-components
export const SHELL_ROUTES: RouteObject[] = [
  {
    path: "/",
    element: <AppShell />,
    children: [
      { index: true, element: <HomeRedirect /> },
      { path: "observe", element: <WorkspaceRoute key="observe" name="Observe"><ObservePage mode="live" /></WorkspaceRoute> },
      { path: "observe/focus", element: <WorkspaceRoute key="observe" name="Observe"><ObservePage mode="focus" /></WorkspaceRoute> },
      { path: "overview", element: <WorkspaceRoute key="overview" name="Overview"><NotYetMigrated id="overview" /></WorkspaceRoute> },
      { path: "equipment", element: <WorkspaceRoute key="equipment" name="Equipment"><NotYetMigrated id="equipment" /></WorkspaceRoute> },
      { path: "equipment/:kind", element: <WorkspaceRoute key="equipment" name="Equipment"><EquipmentDevice /></WorkspaceRoute> },
      { path: "intelligence/*", element: <WorkspaceRoute key="intelligence" name="Intelligence"><NotYetMigrated id="intelligence" /></WorkspaceRoute> },
      { path: "diagnostics/*", element: <WorkspaceRoute key="diagnostics" name="Diagnostics"><NotYetMigrated id="diagnostics" /></WorkspaceRoute> },
      { path: "plan", element: <WorkspaceRoute key="plan" name="Plan"><PlanPlanned /></WorkspaceRoute> },
      { path: "library", element: <WorkspaceRoute key="library" name="Library"><LibraryPlanned /></WorkspaceRoute> },
      { path: "settings", element: <WorkspaceRoute key="settings" name="Settings"><SettingsPage /></WorkspaceRoute> },
      { path: "legacy", element: <WorkspaceRoute key="legacy" name="Legacy console"><LegacyRoute /></WorkspaceRoute> },
      { path: "dashboard", element: <Navigate to={DASHBOARD_REDIRECT_TARGET} replace /> },
      { path: "run", element: <Navigate to={RUN_REDIRECT_TARGET} replace /> },
      { path: "*", element: <WorkspaceRoute key="not-found" name="Page"><NotFound /></WorkspaceRoute> },
    ],
  },
];
