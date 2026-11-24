/*
 * Navigation state shared by the sidebar, rail, bottom nav and sheets.
 */

import { usePrefs } from "@/lib/theme/prefs";
import { readWindowClass } from "@/lib/layout/useWindowClass";
import { useShellUi } from "./shellUi";
import type { WorkspaceDef } from "./workspaces";

/** Whether a workspace entry is the current page. */
export function isActivePath(pathname: string, path: string): boolean {
  return pathname === path || pathname.startsWith(`${path}/`);
}

export function navLabel(ws: WorkspaceDef): string {
  return ws.planned ? `${ws.label} (Planned)` : ws.label;
}

/**
 * Ctrl/Cmd+B (plan 5.3, 5.7): collapse the sidebar to its rail in the
 * Large class; in compact height, open or close the navigation sheet. The
 * rail and the bottom nav have nothing to collapse.
 */
export function toggleNavigation(): void {
  const windowClass = readWindowClass();
  if (windowClass.compactHeight) {
    useShellUi.getState().toggle("nav");
    return;
  }
  if (windowClass.width === "large") {
    const prefs = usePrefs.getState();
    prefs.set({ sidebarCollapsed: !prefs.sidebarCollapsed });
  }
}
