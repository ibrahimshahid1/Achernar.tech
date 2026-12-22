/*
 * Small route elements for src/app/routes.tsx, kept apart so that file
 * holds only the table and its redirect constants.
 */

import { lazy, type ReactNode } from "react";
import { Navigate } from "react-router-dom";
import { WorkspaceBoundary } from "@/components/instrument";
import { usePrefs } from "@/lib/theme/prefs";

import { resolveHome } from "./workspaces";

/** Observe (the other M4 workstream): mode "live" at /observe, "focus" at /observe/focus. */
export const ObservePage = lazy(() => import("@/features/observe/ObservePage"));

export const OverviewPage = lazy(() => import("@/features/overview/OverviewPage"));

export const IntelligencePage = lazy(() => import("@/features/intelligence/IntelligencePage").then((m) => ({ default: m.IntelligencePage })));

export const DiagnosticsPage = lazy(() => import("@/features/diagnostics/DiagnosticsPage").then((m) => ({ default: m.DiagnosticsPage })));

export const PlanPage = lazy(() => import("@/features/plan/PlanPage"));

export const LibraryPage = lazy(() => import("@/features/library/LibraryPage"));

/** Settings loads when first opened. */
export const SettingsPage = lazy(() => import("@/shell/SettingsPage").then((m) => ({ default: m.SettingsPage })));

/** `/`: the last workspace on this device, else the default (plan 5.2). */
export function HomeRedirect() {
  const last = usePrefs((s) => s.lastWorkspace);
  return <Navigate to={resolveHome(last)} replace />;
}

export const EquipmentDevice = lazy(() => import("@/features/equipment/EquipmentPage"));

/**
 * One workspace's error boundary and Suspense (D22): "Loading Observe…" as
 * static text while its chunk loads, the error in the workspace area only.
 * Give each workspace its own React key at the call site, so a crash does
 * not follow the operator to the next one.
 */
export function WorkspaceRoute({ name, children }: { name: string; children: ReactNode }) {
  return <WorkspaceBoundary name={name}>{children}</WorkspaceBoundary>;
}
